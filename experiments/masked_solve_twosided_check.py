#!/usr/bin/env python3
"""The two-sided masked solve (review 12) under threshold CKKS (mhe, Lattigo v6): the clinics decrypt R A S instead
of R A, which hides the eigenvectors of A = a G + c I (with Haar-orthogonal R and S, (RAS)^T (RAS) = S^T A^2 S), and
still obtain the exact LDA model of all data so far after every task.

Per task t (cumulative Enc(G), Enc(C), Enc(N) held by the server, columns packed as in masked_solve_check.py):
  1. decrypt N (K counts);
  2. server: Enc(Q C), Q Haar; decrypt -> tau (as in masked_solve_check.py);
  3. server: Enc(R (G + (c/a) I) S / n) with matmul (R from the left) and colmix (S from the right), and Enc(R C);
     decrypt both; a clinic checks the masked matrix (core.masks.check_masked_matrix) and solves
     Z = (R A S)^-1 R C = S^T A^-1 C (up to known factors);
  4. a clinic: Enc(Z) (Z is known to all clinics), server: Enc(S Z); decrypt -> W1 = A^-1 mu. Here the server learns
     nothing new; the clinics learn S on the K-dimensional span of Z only (the 'zspan' attack of
     decrypt_model_mask.py);
  5-6. K x K products and biases as in masked_solve_check.py.
Scale chain (consortium -logscale 80): matmul 2^50 and colmix 2^35 take Enc(G) to 2^165 < Q = 2^180 for entries up
to 2^14; dividing by n (the total count, known after step 1) keeps the entries of R A S / n below about 25.
R, S, Q are seeded so that the check repeats (a deployment draws them with core.masks.secure_rng).

    FCL_PROFILE=v2 python experiments/masked_solve_twosided_check.py --dataset tissuemnist --regime n150_noniid \\
        --seed 201 --out results/deep_prompts/masked_solve_twosided_check.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decrypt_model_privacy as DMP  # noqa: E402
from masked_solve_check import Consortium, pack_cols, timed, unpack_cols  # noqa: E402

from core import mhe as MHE  # noqa: E402
from core.analytic import lda_weights  # noqa: E402
from core.masks import check_masked_matrix, haar_orthogonal  # noqa: E402

LOG_SCALE, LS_MATMUL, LS_COLMIX = 80, 50, 35


class TwoSidedConsortium(Consortium):
    """Consortium with scale 2^80 and the rotation keys of colmix."""

    def __init__(self, n, exe):                  # noqa: D107  (same steps as Consortium.__init__, other flags)
        self.n, self.exe = n, exe
        self.dir = tempfile.mkdtemp(prefix="mhe_solve2_")
        self.times, self.bytes_dec, self.unscale = {}, 0, {}
        t0 = time.perf_counter()
        self.run("setup", "-dir", self.dir, "-parties", n, "-solve", "-logscale", LOG_SCALE)
        for i in range(n):
            self.run("keyshare", "-dir", self.dir, "-state", self.st(i), "-party", i)
        self.run("combinekeys", "-dir", self.dir)
        self.times["keygen_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        for i in range(n):
            self.run("gkgshare", "-dir", self.dir, "-state", self.st(i), "-party", i, "-colmix")
        self.run("gkgcombine", "-dir", self.dir, "-colmix")
        self.times["rotation_keys_s"] = time.perf_counter() - t0
        self.gkg_share_mb = os.path.getsize(self.f("mhe_gkg_0.bin")) / 2 ** 20
        self.gk_mb = os.path.getsize(self.f("mhe_gk.bin")) / 2 ** 20

    def matmul_raw(self, P, ct, out, add=None):
        """Enc(P X + add) with P as given (the caller keeps every entry at most 1 in absolute value)."""
        assert np.abs(P).max() <= 1.0 + 1e-12
        MHE.write_vec(self.f("P.f64"), P.ravel())
        extra = []
        if add is not None:
            MHE.write_vec(self.f("Z.f64"), add)
            extra = ["-add", self.f("Z.f64")]
        self.run("matmul", "-dir", self.dir, "-mat", self.f("P.f64"), "-dim", P.shape[0], "-in", ct,
                 "-out", self.f(out + ".ct"), "-logscale", LS_MATMUL, *extra)
        os.remove(self.f("P.f64"))
        return self.f(out + ".ct")

    def colmix(self, S, ct, out, d):
        """Enc(X S) for the column-packed Enc(X); entries of S at most 1 in absolute value."""
        assert np.abs(S).max() <= 1.0 + 1e-12
        MHE.write_vec(self.f("S.f64"), S.ravel())
        self.run("colmix", "-dir", self.dir, "-mat", self.f("S.f64"), "-rows", S.shape[0], "-cols", S.shape[1],
                 "-dim", d, "-in", ct, "-out", self.f(out + ".ct"), "-logscale", LS_COLMIX)
        os.remove(self.f("S.f64"))
        return self.f(out + ".ct")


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
    con = TwoSidedConsortium(nc, a.exe)
    tm, per_task = {}, []
    G_ct = C_ct = N_ct = None
    Gp, Cp, Np = np.zeros((d, d)), np.zeros((d, K)), np.zeros(K)
    try:
        for t in range(DMP.TASKS):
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
            # 1. counts
            N = np.round(timed(tm, "decrypt_s", con.decrypt, N_ct)[:K])
            ok = N > 0.5
            n_tot, k_ok = N[ok].sum(), ok.sum()
            # 2. tau from |Q C_k| (Q Haar, normalised to max |entry| 1 by con.matmul)
            Q = haar_orthogonal(d, np.random.default_rng(50_000 + 10 * a.seed + t))
            QC = unpack_cols(timed(tm, "decrypt_s", con.decrypt, timed(tm, "server_matmul_s", con.matmul, Q, C_ct,
                                                                             "QC")), d, K)
            tau = (n_tot - (np.sum(QC[:, ok] ** 2, 0) / N[ok]).sum()) / max(1.0, n_tot - k_ok) / d
            aa, cc = (1 - DMP.SHRINK) / max(1.0, n_tot - k_ok), DMP.SHRINK * tau
            # 3. two-sided masked matrix R (G + (c/a) I) S / n and R C
            R = haar_orthogonal(d, np.random.default_rng(60_000 + 10 * a.seed + t))
            S = haar_orthogonal(d, np.random.default_rng(70_000 + 10 * a.seed + t))
            rho_r, rho_s = np.abs(R).max(), np.abs(S).max()
            Rn = R / (rho_r * n_tot)
            M1_ct = timed(tm, "server_matmul_s", con.matmul_raw, Rn, G_ct, "M1", add=pack_cols((cc / aa) * Rn))
            M_ct = timed(tm, "server_colmix_s", con.colmix, S / rho_s, M1_ct, "M", d)
            V_ct = timed(tm, "server_matmul_s", con.matmul_raw, R / rho_r, C_ct, "V")
            Mm = unpack_cols(timed(tm, "decrypt_s", con.decrypt, M_ct), d, d)
            RC = unpack_cols(timed(tm, "decrypt_s", con.decrypt, V_ct), d, K)
            check_masked_matrix(Mm)
            Z = np.linalg.solve(Mm, RC)
            zeta = float(np.abs(Z).max())
            # 4. W1 = S Z under encryption: Z encrypted by a clinic, S applied by the server
            Z_ct = timed(tm, "encrypt_s", con.encrypt, pack_cols(Z / zeta), "Zc")
            SZ = unpack_cols(timed(tm, "decrypt_s", con.decrypt,
                                   timed(tm, "server_matmul_s", con.matmul_raw, S / rho_s, Z_ct, "SZ")), d, K)
            # Z = rho_s n S^T (G + (c/a) I)^-1 C, hence SZ = (S / rho_s)(Z / zeta) = (n / zeta) (G + (c/a) I)^-1 C
            Ginv_C = SZ * zeta / n_tot
            W1 = Ginv_C / aa / np.where(ok, N, 1.0)[None, :]
            W1[:, ~ok] = 0.0
            # 5. K x K product under encryption -> Woodbury (as in masked_solve_check.py)
            P1 = np.zeros((d, d))
            P1[:K] = W1.T
            X = unpack_cols(timed(tm, "decrypt_s", con.decrypt, timed(tm, "clinic_matmul_s", con.matmul, P1, C_ct,
                                                                            "X1")), d, K)[:K]
            Kmat = (X / np.where(ok, N, 1.0)[None, :]).T
            W = W1 @ np.linalg.inv(np.eye(K) - aa * np.diag(np.where(ok, N, 0.0)) @ Kmat)
            # 6. biases
            P2 = np.zeros((d, d))
            P2[:K] = W.T
            X2 = unpack_cols(timed(tm, "decrypt_s", con.decrypt, timed(tm, "clinic_matmul_s", con.matmul, P2, C_ct,
                                                                             "X2")), d, K)[:K]
            b = -0.5 * np.diag(X2) / np.where(ok, N, 1.0)
            b[~ok] = -np.inf
            W_ref, b_ref = lda_weights(Gp, Cp, Np, shrink=DMP.SHRINK)
            pr, pr_ref = (Fq @ W + b).argmax(1), (Fq @ W_ref + b_ref).argmax(1)
            fin = np.isfinite(b_ref)
            A_true = aa * Gp + cc * np.eye(d)
            rec = {"task": t + 1, "max_rel_dev_W": float(np.abs(W - W_ref).max() / np.abs(W_ref).max()),
                   "max_abs_dev_b": float(np.abs(b[fin] - b_ref[fin]).max()),
                   "max_rel_dev_masked_matrix": float(np.abs(Mm - Rn @ (Gp + (cc / aa) * np.eye(d)) @ S / rho_s).max()
                                                      / np.abs(Mm).max()),
                   "cond_masked": float(np.linalg.cond(Mm)), "cond_A": float(np.linalg.cond(A_true)),
                   "counts_exact": bool(np.array_equal(N, Np)), "prediction_agreement": float((pr == pr_ref).mean()),
                   "images_compared": int(len(pr)), "acc_masked": float((pr == yq).mean()),
                   "acc_plain": float((pr_ref == yq).mean()),
                   "G_ct_MiB": os.path.getsize(G_ct) / 2 ** 20, "masked_ct_MiB": os.path.getsize(M_ct) / 2 ** 20}
            per_task.append(rec)
            print(json.dumps(rec), flush=True)
    finally:
        out = {"dataset": a.dataset, "regime": a.regime, "seed": a.seed, "clinics": nc, "per_task": per_task,
               "times_s": {**con.times, **tm}, "rotation_key_share_MiB_per_clinic": con.gkg_share_mb,
               "rotation_keys_MiB": con.gk_mb, "decrypted_ciphertext_MiB_total": con.bytes_dec / 2 ** 20,
               "scales_log2": {"fresh": LOG_SCALE, "matmul": LS_MATMUL, "colmix": LS_COLMIX},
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
