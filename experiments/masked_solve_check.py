#!/usr/bin/env python3
"""The masked solve of experiments/decrypt_model_privacy.py (R1) run under threshold CKKS (mhe, Lattigo v6): the
clinics decrypt only masked matrices and K x K products, and obtain the LDA model of all data so far after every
task. Checks that the model equals the plaintext LDA of core.analytic.lda_weights and that it predicts the same
classes; reports the time and size of every step.

Per task t, with the cumulative sums Enc(G), Enc(C), Enc(N) held by the server (columns of G and C in blocks of 512
slots, eight per ciphertext; N = 2^13):
  1. decrypt N (K counts);
  2. server: Enc(Q C), Q a fresh Haar-random orthogonal d x d matrix; decrypt -> |C_k| for every class -> tau
     (tr G = sum of the counts for unit-norm features);
  3. server: Enc(R (G + (c/a) I)) and Enc(R C), R a fresh Gaussian d x d matrix; decrypt -> W1 = A^-1 mu with
     A = a G + c I;
  4. a clinic: Enc(W1^T C) (W1 is plaintext to the clinics); decrypt -> K x K -> W = W1 (I - a diag(N) mu^T W1)^-1;
  5. a clinic: Enc(W^T C); decrypt -> biases b_k = -(W^T C)_kk / (2 N_k).
Every decryption is joint (all three clinics issue smudged shares, 2^64 at scale 2^150 after matmul). Plaintext
matrices are sent to matmul with max |entry| 1 and the decrypted values scaled back.

    FCL_PROFILE=v2 python experiments/masked_solve_check.py --dataset tissuemnist --regime n150_noniid --seed 201 \\
        --out results/deep_prompts/masked_solve_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decrypt_model_privacy as DMP  # noqa: E402

from core import mhe as MHE  # noqa: E402
from core.analytic import lda_weights  # noqa: E402

SLOTS, B = 4096, 512
PER = SLOTS // B


def pack_cols(X):
    """d x m matrix -> vector: column j in slots (j // 8) * 4096 + (j % 8) * 512 + [0, d)."""
    d, m = X.shape
    v = np.zeros(((m + PER - 1) // PER) * SLOTS)
    for j in range(m):
        o = (j // PER) * SLOTS + (j % PER) * B
        v[o:o + d] = X[:, j]
    return v


def unpack_cols(v, d, m):
    return np.stack([v[(j // PER) * SLOTS + (j % PER) * B:][:d] for j in range(m)], axis=1)


class Consortium:
    def __init__(self, n, exe):
        self.n, self.exe = n, exe
        self.dir = tempfile.mkdtemp(prefix="mhe_solve_")
        self.times, self.bytes_dec, self.unscale = {}, 0, {}
        t0 = time.perf_counter()
        self.run("setup", "-dir", self.dir, "-parties", n, "-solve")
        for i in range(n):
            self.run("keyshare", "-dir", self.dir, "-state", self.st(i), "-party", i)
        self.run("combinekeys", "-dir", self.dir)
        self.times["keygen_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        for i in range(n):
            self.run("gkgshare", "-dir", self.dir, "-state", self.st(i), "-party", i)
        self.run("gkgcombine", "-dir", self.dir)
        self.times["rotation_keys_s"] = time.perf_counter() - t0
        self.gkg_share_mb = os.path.getsize(self.f("mhe_gkg_0.bin")) / 2 ** 20
        self.gk_mb = os.path.getsize(self.f("mhe_gk.bin")) / 2 ** 20

    def run(self, *args):
        r = subprocess.run([self.exe, *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if r.returncode != 0:
            raise RuntimeError(f"mhe {args[0]}: {r.stderr.strip() or r.stdout.strip()}")
        return r.stdout

    def st(self, i):
        return os.path.join(self.dir, f"clinic{i}")

    def f(self, name):
        return os.path.join(self.dir, name)

    def encrypt(self, v, name):
        MHE.write_vec(self.f(name + ".f64"), v)
        self.run("encrypt", "-dir", self.dir, "-in", self.f(name + ".f64"), "-out", self.f(name + ".ct"))
        os.remove(self.f(name + ".f64"))
        return self.f(name + ".ct")

    def add(self, out, *cts):
        self.run("add", "-dir", self.dir, "-out", self.f(out + ".ct"), *cts)
        return self.f(out + ".ct")

    def matmul(self, P, ct, out, add=None):
        """Enc(P X + add); P is sent with max |entry| 1 (its plaintext scale is 2^50) and the scaling is kept in
        self.unscale[out] for the decrypted values."""
        s = float(np.abs(P).max())
        MHE.write_vec(self.f("P.f64"), (P / s).ravel())
        extra = []
        if add is not None:
            MHE.write_vec(self.f("Z.f64"), add / s)
            extra = ["-add", self.f("Z.f64")]
        self.unscale[self.f(out + ".ct")] = s
        self.run("matmul", "-dir", self.dir, "-mat", self.f("P.f64"), "-dim", P.shape[0], "-in", ct,
                 "-out", self.f(out + ".ct"), *extra)
        os.remove(self.f("P.f64"))
        return self.f(out + ".ct")

    def decrypt(self, ct):
        shares = []
        for i in range(self.n):
            self.run("decshare", "-dir", self.dir, "-state", self.st(i), "-in", ct, "-out", self.f(f"sh{i}.bin"))
            shares.append(self.f(f"sh{i}.bin"))
        self.run("combinedec", "-dir", self.dir, "-in", ct, "-out", self.f("dec.f64"), *shares)
        self.bytes_dec += os.path.getsize(ct)
        return MHE.read_vec(self.f("dec.f64")) * self.unscale.get(ct, 1.0)

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def timed(store, key, fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    store[key] = store.get(key, 0.0) + time.perf_counter() - t0
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="tissuemnist")
    ap.add_argument("--regime", default="n150_noniid", choices=list(DMP.REGIMES))
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--exe", default=MHE.binary())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    F, y = DMP.features(a.dataset)
    K = int(y.max()) + 1
    nc, ni, nonid, newcls = DMP.REGIMES[a.regime]
    if nc != 3:
        raise SystemExit("the check runs three clinics")
    rng = np.random.default_rng(a.seed)
    clinics = DMP.make_fed(y, nc, ni, nonid, rng, K)
    if newcls:
        groups = np.array_split(np.random.default_rng(1000 + a.seed).permutation(K), DMP.TASKS)
        T = [[c[np.isin(y[c], g)] for g in groups] for c in clinics]
    else:
        T = [np.array_split(c, DMP.TASKS) for c in clinics]
    pool = np.setdiff1d(np.arange(len(y)), np.concatenate(clinics))
    Fq, yq = F[pool], y[pool]           # images no clinic holds: prediction agreement (no accuracy claim)
    d = F.shape[1]
    con = Consortium(nc, a.exe)
    tm, per_task = {}, []
    G_ct = C_ct = N_ct = None
    Gp, Cp, Np = np.zeros((d, d)), np.zeros((d, K)), np.zeros(K)
    try:
        for t in range(DMP.TASKS):
            # every clinic encrypts its sums of this task; the server adds them to the cumulative ciphertexts
            new = []
            for i in range(nc):
                G, C, N = DMP.sums(F[T[i][t]], y[T[i][t]], K)
                Gp, Cp, Np = Gp + G, Cp + C, Np + N
                new.append((timed(tm, "encrypt_s", con.encrypt, pack_cols(G), f"G{i}"),
                            timed(tm, "encrypt_s", con.encrypt, pack_cols(C), f"C{i}"),
                            timed(tm, "encrypt_s", con.encrypt, N, f"N{i}")))
            G_ct = timed(tm, "server_add_s", con.add, "Gc", *([G_ct] if G_ct else []), *[x[0] for x in new])
            C_ct = timed(tm, "server_add_s", con.add, "Cc", *([C_ct] if C_ct else []), *[x[1] for x in new])
            N_ct = timed(tm, "server_add_s", con.add, "Nc", *([N_ct] if N_ct else []), *[x[2] for x in new])
            sizes = {"G_ct_MiB": os.path.getsize(G_ct) / 2 ** 20, "C_ct_MiB": os.path.getsize(C_ct) / 2 ** 20}
            # 1. counts
            N = np.round(timed(tm, "decrypt_s", con.decrypt, N_ct)[:K])
            ok = N > 0.5
            # 2. tau from |Q C_k|
            Q, _ = np.linalg.qr(np.random.default_rng(50_000 + 10 * a.seed + t).normal(size=(d, d)))
            QC = unpack_cols(timed(tm, "decrypt_s", con.decrypt, timed(tm, "server_matmul_s", con.matmul, Q, C_ct,
                                                                             "QC")), d, K)
            n_tot, k_ok = N[ok].sum(), ok.sum()
            tau = (n_tot - (np.sum(QC[:, ok] ** 2, 0) / N[ok]).sum()) / max(1.0, n_tot - k_ok) / d
            aa, cc = (1 - DMP.SHRINK) / max(1.0, n_tot - k_ok), DMP.SHRINK * tau
            # 3. masked solve
            R = np.random.default_rng(60_000 + 10 * a.seed + t).normal(size=(d, d))
            # R (G + (c/a) I) = R A / a: the masking matrix itself, no small factor in the plaintext
            M_ct = timed(tm, "server_matmul_s", con.matmul, R, G_ct, "M", add=pack_cols((cc / aa) * R))
            V_ct = timed(tm, "server_matmul_s", con.matmul, R, C_ct, "V")
            Mm = unpack_cols(timed(tm, "decrypt_s", con.decrypt, M_ct), d, d)
            RC = unpack_cols(timed(tm, "decrypt_s", con.decrypt, V_ct), d, K)
            W1 = np.linalg.solve(Mm, RC) / np.where(ok, N, 1.0)[None, :] / aa
            W1[:, ~ok] = 0.0
            # 4. K x K product under encryption -> Woodbury
            P1 = np.zeros((d, d))
            P1[:K] = W1.T
            X = unpack_cols(timed(tm, "decrypt_s", con.decrypt, timed(tm, "clinic_matmul_s", con.matmul, P1, C_ct,
                                                                            "X1")), d, K)[:K]
            Kmat = (X / np.where(ok, N, 1.0)[None, :]).T        # Kmat[k, l] = mu_k^T W1_l
            W = W1 @ np.linalg.inv(np.eye(K) - aa * np.diag(np.where(ok, N, 0.0)) @ Kmat)
            # 5. biases
            P2 = np.zeros((d, d))
            P2[:K] = W.T
            X2 = unpack_cols(timed(tm, "decrypt_s", con.decrypt, timed(tm, "clinic_matmul_s", con.matmul, P2, C_ct,
                                                                             "X2")), d, K)[:K]
            b = -0.5 * np.diag(X2) / np.where(ok, N, 1.0)
            b[~ok] = -np.inf
            W_ref, b_ref = lda_weights(Gp, Cp, Np, shrink=DMP.SHRINK)
            pr, pr_ref = (Fq @ W + b).argmax(1), (Fq @ W_ref + b_ref).argmax(1)
            fin = np.isfinite(b_ref)
            rec = {"task": t + 1, "max_rel_dev_W": float(np.abs(W - W_ref).max() / np.abs(W_ref).max()),
                   "max_abs_dev_b": float(np.abs(b[fin] - b_ref[fin]).max()),
                   "counts_exact": bool(np.array_equal(N, Np)), "prediction_agreement": float((pr == pr_ref).mean()),
                   "images_compared": int(len(pr)), "acc_masked": float((pr == yq).mean()),
                   "acc_plain": float((pr_ref == yq).mean()), **sizes}
            per_task.append(rec)
            print(json.dumps(rec), flush=True)
    finally:
        out = {"dataset": a.dataset, "regime": a.regime, "seed": a.seed, "clinics": nc, "per_task": per_task,
               "times_s": {**con.times, **tm}, "rotation_key_share_MiB_per_clinic": con.gkg_share_mb,
               "rotation_keys_MiB": con.gk_mb, "decrypted_ciphertext_MiB_total": con.bytes_dec / 2 ** 20,
               "exe": os.path.basename(a.exe)}
        con.close()
        prev = {}
        if os.path.exists(a.out):
            prev = json.load(open(a.out, encoding="utf-8"))
        prev[f"{a.dataset}|{a.regime}|{a.seed}"] = out
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(prev, fh, indent=1)
        print(json.dumps(out["times_s"]), flush=True)


if __name__ == "__main__":
    main()
