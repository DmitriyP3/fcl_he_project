#!/usr/bin/env python3
"""The masked solve as a tool (apps/clinic_masked.py) on real features: N clinics, three tasks, every party a
separate process exchanging files, threshold CKKS at N = 2^14; deviating clinics and a deviating server in between.

Per run (dataset, regime of experiments/decrypt_model_privacy.py, seed, number of clinics, --pq or not). The pool
images that no clinic holds are split at random (seed) into: a reserve for the rounds after the tasks (50 per clinic
and round), 300 hold-out images per honest clinic (correctly labelled), 1000 images for the poisoner, and the
evaluation pool (the rest).
  setup        with --pq: an attacker able to forge Ed25519 (modelled by holding clinic 1's Ed25519 key) replaces
               clinic 1's box key before pqpair; clinic 0 must refuse it (ML-DSA); the key is then restored
  rounds 1-3   one task each: every clinic's model must equal the plaintext LDA (core.analytic.lda_weights,
               shrinkage 0.1) of all images so far; predictions compared on the evaluation pool
  round 4      no new images; the last clinic encrypts unit vectors instead of Z (with them S would be revealed):
               the server must refuse to apply S
  round 5      no new images; the last clinic submits own - ct_1 (ciphertext cancellation, mhe/cancel): every
               clinic must refuse the round
  round 6      no new images, honest: the model must again equal the LDA after task 3
  round 7      clinic 0 sends 50 reserve images, all others empty updates: clinic 0 must refuse (isolation)
  round 8      clinics 0..N-2 send 50 reserve images, the last clinic an encryption of counts -1000 for class 0:
               every honest clinic must refuse (negative counts)
  round 9      clinics 0..N-2 send 50 reserve images, the last clinic its 1000 images with labels y+1 mod K
               (label-flipping poisoning); clinics 0..N-2 advance with their hold-out images (tolerance 0.02):
               which model each keeps, and the accuracies of the joint, local and kept models on the evaluation pool
  round 10     the server replaces the collective public key by the key of its own secret: every clinic must refuse
               to encrypt; then it changes consortium.json ("pairmask": false): every clinic must refuse
Separately, on the same task-1 images: the unchanged apps/clinic_tool.py under the same key substitution (the server
decrypts the sum of the round alone; relative error of what it reads).
Times are wall-clock times of the tool's commands, all parties on one machine, one after the other.

    FCL_PROFILE=v2 python experiments/masked_tool_check.py --dataset pathmnist --regime n150_noniid --seed 701 \\
        --clinics 3 --out results/deep_prompts/masked_tool_dev.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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

from apps import clinic_masked as CM  # noqa: E402
from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, lda_weights, pack  # noqa: E402

TOL = 0.02


def call(times, key, tool, *args, check=True):
    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", tool), *map(str, args)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    times[key] = times.get(key, 0.0) + time.perf_counter() - t0
    out = r.stdout + r.stderr
    if check and r.returncode != 0:
        raise RuntimeError(f"{tool} {args[0]}: {out}")
    return r.returncode, out


def evil_key(work, cons):
    """Public key (and box key) of a one-party consortium with the same parameters, whose secret the server holds."""
    evil = os.path.join(work, "evil")
    if not os.path.exists(os.path.join(evil, "mhe_cpk.bin")):
        os.makedirs(evil, exist_ok=True)
        pj = json.load(open(os.path.join(cons, "mhe_params.json")))
        pj["parties"], pj["threshold"] = 1, 1
        json.dump(pj, open(os.path.join(evil, "mhe_params.json"), "w"))
        mhe.run("keyshare", "-dir", evil, "-state", os.path.join(work, "evil_state"), "-party", 0)
        mhe.run("combinekeys", "-dir", evil)
    return evil


class Run:
    def __init__(self, work, n, K, pq):
        self.work, self.n, self.K, self.pq = work, n, K, pq
        self.cons, self.srv = os.path.join(work, "cons"), os.path.join(work, "srv")
        self.states = [os.path.join(work, f"s{i}") for i in range(n)]
        self.times = {}

    def call(self, key, tool, *args, check=True):
        return call(self.times, key, tool, *args, check=check)

    def setup(self, d, rec):
        cl = [f"c{k}" for k in range(self.K)]
        self.call("setup", "clinic_masked.py", "init", "--dir", self.cons, "--classes", *cl, "--parties", self.n,
                  "--dim", d, *(["--pq"] if self.pq else []))
        fps, gps = [], []
        for i, st in enumerate(self.states):
            out = self.call("setup", "clinic_masked.py", "keyshare", "--dir", self.cons, "--state", st,
                            "--party", i)[1]
            fps.append(re.search(r"fingerprint ([0-9a-f]{16})", out).group(1))
            if self.pq:
                gps.append(re.search(r"ML-DSA fingerprint ([0-9a-f]{16})", out).group(1))
        for st in self.states:
            self.call("setup", "clinic_masked.py", "pin", "--dir", self.cons, "--state", st, "--fingerprints", *fps,
                      *(["--mldsa-fingerprints", *gps] if self.pq else []))
        self.call("setup", "clinic_tool.py", "combinekeys", "--dir", self.cons)
        if self.pq:
            for st in self.states:
                self.call("setup", "clinic_masked.py", "pqkey", "--dir", self.cons, "--state", st)
            rec["forged_ed25519_box_key"] = self.forged_box_key()
            for step in ("pqpair", "pqopen"):
                for st in self.states:
                    self.call("setup", "clinic_masked.py", step, "--dir", self.cons, "--state", st)
        for st in self.states:
            self.call("rotation_keys", "clinic_masked.py", "rotkey", "--dir", self.cons, "--state", st)
        self.call("rotation_keys", "clinic_masked.py", "rotcombine", "--dir", self.cons)

    def forged_box_key(self):
        box, bsig = (os.path.join(self.cons, f) for f in ("mhe_box_1.pub", "mhe_box_1.sig"))
        keep = [open(p, "rb").read() for p in (box, bsig)]
        shutil.copy(os.path.join(evil_key(self.work, self.cons), "mhe_box_0.pub"), box)
        mhe.run("sign", "-state", self.states[1], "-in", box, "-context", "box|party=1", "-out", bsig)
        try:
            mhe.run("verify", "-dir", self.cons, "-state", self.states[0], "-party", 1, "-in", box,
                    "-context", "box|party=1", "-sig", bsig)
            ed_ok = True
        except RuntimeError:
            ed_ok = False
        rc, out = self.call("attacks", "clinic_masked.py", "pqpair", "--dir", self.cons, "--state", self.states[0],
                            check=False)
        for p, b in zip((box, bsig), keep):
            with open(p, "wb") as fh:
                fh.write(b)
        return {"ed25519_check_accepts": ed_ok, "refused": rc != 0 and "INVALID mhe_box_1.pub" in out
                and "ML-DSA" in out, "message": out[-300:]}

    def encrypt(self, r, feats, only=None):
        for i, st in enumerate(self.states):
            if only is not None and i not in only:
                continue
            args = ["--empty"] if feats is None or feats[i] is None else ["--features", feats[i]]
            self.call("encrypt", "clinic_masked.py", "encrypt", "--dir", self.cons, "--state", st, "--round", r,
                      *args)

    def step(self, r, holdouts=None):
        outs = [self.call("server", "clinic_masked.py", "server", "--dir", self.cons, "--server-state", self.srv,
                          "--round", r, check=False)]
        for i, st in enumerate(self.states):
            extra = ["--holdout", holdouts[i], "--tolerance", TOL] if holdouts and holdouts[i] else []
            outs.append(self.call("clinic", "clinic_masked.py", "advance", "--dir", self.cons, "--state", st, *extra,
                                  check=False))
        return outs

    def drive(self, r, until=None, passes=12, holdouts=None):
        for _ in range(passes):
            outs = self.step(r, holdouts)
            if any(rc != 0 for rc, _ in outs):
                return outs
            if until is not None and until():
                return outs
            if all(f"round {r} done" in o or f"model of round {r}" in o for _, o in outs[1:]):
                return outs
        raise RuntimeError(f"round {r} did not finish: {outs}")

    def models(self):
        return [np.load(os.path.join(st, "masked_model.npz")) for st in self.states]


def _forge_z(run, r, d, K, B, slots):
    i = run.n - 1
    X = np.zeros((d, K))
    X[:K, :K] = np.eye(K)
    with tempfile.TemporaryDirectory() as tmp:
        mhe.write_vec(os.path.join(tmp, "x.f64"), CM.pack_cols(X, B, slots))
        mhe.run_helper("msolve", "detenc", "-dir", run.cons, "-in", os.path.join(tmp, "x.f64"), "-seed", "cd" * 32,
                       "-out", os.path.join(tmp, "x.ct"))
        ctx = f"masked-z|party={i}|round={r}"
        mhe.run("sign", "-state", run.states[i], "-in", os.path.join(tmp, "x.ct"), "-context", ctx,
                "-out", os.path.join(tmp, "x.sig"))
        blobs = [open(os.path.join(tmp, "x.ct"), "rb").read(), open(os.path.join(tmp, "x.sig"), "rb").read()]
        if run.pq:
            mhe.run_helper("sig", "sign", "-state", run.states[i], "-in", os.path.join(tmp, "x.ct"), "-context", ctx,
                           "-out", os.path.join(tmp, "x.mldsa"))
            blobs.append(open(os.path.join(tmp, "x.mldsa"), "rb").read())
        hf.save_update(os.path.join(run.cons, "rounds", str(r), f"z_{i}.npz"), blobs,
                       {"step": "z", "round": r, "party": i})


def _publish_forged(run, r, i, ct_path, meta):
    """Sign a ciphertext of clinic i's choice like an update of round r and put it in place of its update."""
    rd = os.path.join(run.cons, "rounds", str(r))
    os.makedirs(rd, exist_ok=True)
    ctx = f"update|party={i}|round={r}"
    with tempfile.TemporaryDirectory() as tmp:
        mhe.run("sign", "-state", run.states[i], "-in", ct_path, "-context", ctx, "-out", os.path.join(tmp, "f.sig"))
        if run.pq:
            mhe.run_helper("sig", "sign", "-state", run.states[i], "-in", ct_path, "-context", ctx,
                           "-out", os.path.join(tmp, "f.mldsa"))
            meta = dict(meta, mldsa=open(os.path.join(tmp, "f.mldsa"), "rb").read().hex())
        forged = open(ct_path, "rb").read()
        hf.save_update(os.path.join(rd, f"upd_{i}.npz"), [forged, open(os.path.join(tmp, "f.sig"), "rb").read()],
                       meta)
    st = run.states[i]
    with open(os.path.join(st, f"masked_update_{r}.txt"), "w") as fh:
        fh.write(hashlib.sha256(forged).hexdigest())


def _forge_cancel(run, r):
    i = run.n - 1
    rd = os.path.join(run.cons, "rounds", str(r))
    b1, _ = hf.load_update(os.path.join(rd, "upd_0.npz"))
    bi, mi = hf.load_update(os.path.join(rd, f"upd_{i}.npz"))
    with tempfile.TemporaryDirectory() as tmp:
        for name, b in (("own.ct", bi[0]), ("c.ct", b1[0])):
            with open(os.path.join(tmp, name), "wb") as fh:
                fh.write(b)
        f = os.path.join(tmp, "forged.ct")
        mhe.run_helper("cancel", "-dir", run.cons, "-own", os.path.join(tmp, "own.ct"), "-out", f,
                       os.path.join(tmp, "c.ct"))
        _publish_forged(run, r, i, f, {k: v for k, v in mi.items() if k != "mldsa"})


def _forge_negative_counts(run, r, d, K, B, slots, cons):
    """The last clinic encrypts zero sums and counts -1000 for class 0, masked like an honest update."""
    i = run.n - 1
    cnt = np.zeros(slots)
    cnt[0] = -1000.0
    v = np.concatenate([CM.pack_cols(np.zeros((d, d)), B, slots), CM.pack_cols(np.zeros((d, K)), B, slots), cnt])
    st = run.states[i]
    with tempfile.TemporaryDirectory() as tmp:
        ct = os.path.join(tmp, "v.ct")
        mhe.write_vec(os.path.join(tmp, "v.f64"), v)
        mhe.run("encrypt", "-dir", run.cons, "-in", os.path.join(tmp, "v.f64"), "-out", ct)
        peers = ",".join(map(str, range(run.n)))
        mhe.run_helper("pairmask", "-dir", run.cons, "-state", st, "-round", r, "-peers", peers, "-in", ct,
                       "-out", ct)
        if run.pq:
            mhe.run_helper("pq", "mask", "-dir", run.cons, "-state", st, "-round", r, "-peers", peers, "-in", ct,
                           "-out", ct)
        _publish_forged(run, r, i, ct, {"scheme": "threshold", "masked_solve": True, "party": i, "round": r,
                                        "n_floats": int(len(v)), "feature_dim": d, "n_classes": K, "dp": None})
    with open(os.path.join(st, "masked_rounds.txt"), "a") as fh:
        fh.write(f"{r}\n")
    np.savez(os.path.join(st, f"masked_own_{r}.npz"), G=np.zeros((d, d)), C=np.zeros((d, K)), N=np.zeros(K))


def clinic_tool_substitution(work, F, y, idx_per_clinic, K, d):
    """The unchanged clinic_tool.py: the server substitutes the collective key; what it decrypts alone."""
    times = {}
    cons = os.path.join(work, "ct_cons")
    states = [os.path.join(work, f"ct_s{i}") for i in range(len(idx_per_clinic))]
    call(times, "x", "clinic_tool.py", "init", "--dir", cons, "--classes", *[f"c{k}" for k in range(K)], "--dim", d,
         "--scheme", "threshold", "--parties", len(states))
    fps = [re.search(r"fingerprint ([0-9a-f]{16})",
                     call(times, "x", "clinic_tool.py", "keyshare", "--dir", cons, "--state", st, "--party", i)[1])
           .group(1) for i, st in enumerate(states)]
    for st in states:
        call(times, "x", "clinic_tool.py", "pin", "--dir", cons, "--state", st, "--fingerprints", *fps)
    call(times, "x", "clinic_tool.py", "combinekeys", "--dir", cons)
    evil = os.path.join(work, "ct_evil")
    os.makedirs(evil)
    pj = json.load(open(os.path.join(cons, "mhe_params.json")))
    pj["parties"], pj["threshold"] = 1, 1
    json.dump(pj, open(os.path.join(evil, "mhe_params.json"), "w"))
    mhe.run("keyshare", "-dir", evil, "-state", os.path.join(work, "ct_evs"), "-party", 0)
    mhe.run("combinekeys", "-dir", evil)
    shutil.copy(os.path.join(evil, "mhe_cpk.bin"), os.path.join(cons, "mhe_cpk.bin"))
    cts, ref = [], 0.0
    for i, (st, idx) in enumerate(zip(states, idx_per_clinic)):
        f, u = os.path.join(work, f"ct_f{i}.npz"), os.path.join(work, f"ct_u{i}.npz")
        np.savez(f, X=F[idx], y=y[idx], classes=np.array([f"c{k}" for k in range(K)]))
        call(times, "x", "clinic_tool.py", "encrypt", "--dir", cons, "--state", st, "--features", f, "--out", u)
        cts.append(os.path.join(work, f"ct_{i}.ct"))
        with open(cts[-1], "wb") as fh:
            fh.write(hf.load_update(u)[0][0])
        ref = ref + pack(*client_stats(feature_map(F[idx]), y[idx], K))
    sm, sh, out = (os.path.join(work, x) for x in ("ct_sum.ct", "ct_sh.bin", "ct_v.f64"))
    mhe.run("add", "-dir", evil, "-out", sm, *cts)
    mhe.run("decshare", "-dir", evil, "-state", os.path.join(work, "ct_evs"), "-in", sm, "-out", sh)
    mhe.run("combinedec", "-dir", evil, "-in", sm, "-out", out, sh)
    v = mhe.read_vec(out)[:len(ref)]
    mhe.run("decshare", "-dir", evil, "-state", os.path.join(work, "ct_evs"), "-in", cts[0], "-out", sh)
    mhe.run("combinedec", "-dir", evil, "-in", cts[0], "-out", out, sh)
    v0 = mhe.read_vec(out)[:len(ref)]
    return {"server_reads_sum_rel_err": float(np.abs(v - ref).max() / np.abs(ref).max()),
            "single_update_max_abs": float(np.abs(v0).max()), "values": int(len(ref))}


def check_model(ms, Gp, Cp, Np, F, y, ev):
    W, b = ms[0]["W"], ms[0]["b"]
    W_ref, b_ref = lda_weights(Gp, Cp, Np, shrink=DMP.SHRINK)
    fin = np.isfinite(b_ref)
    pr, pr_ref = (F[ev] @ W + b).argmax(1), (F[ev] @ W_ref + b_ref).argmax(1)
    return {"max_rel_dev_W": float(np.abs(W - W_ref).max() / np.abs(W_ref).max()),
            "max_abs_dev_b": float(np.abs(b[fin] - b_ref[fin]).max()),
            "classes_match": bool(np.array_equal(np.isfinite(b), fin)),
            "clinics_identical": all(np.array_equal(m["W"], W) and np.array_equal(m["b"], b) for m in ms),
            "prediction_agreement": float((pr == pr_ref).mean()), "images_compared": int(len(ev)),
            "acc_masked": float((pr == y[ev]).mean()), "acc_plain": float((pr_ref == y[ev]).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--regime", default="n150_noniid", choices=list(DMP.REGIMES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--clinics", type=int, default=3)
    ap.add_argument("--pq", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    F, y = DMP.features(a.dataset)
    K, d = int(y.max()) + 1, F.shape[1]
    _, ni, nonid, newcls = DMP.REGIMES[a.regime]
    rng = np.random.default_rng(a.seed)
    clinics = DMP.make_fed(y, a.clinics, ni, nonid, rng, K)
    if newcls:
        groups = np.array_split(np.random.default_rng(1000 + a.seed).permutation(K), DMP.TASKS)
        T = [[c[np.isin(y[c], g)] for g in groups] for c in clinics]
    else:
        T = [np.array_split(c, DMP.TASKS) for c in clinics]
    pool = np.random.default_rng(2000 + a.seed).permutation(np.setdiff1d(np.arange(len(y)), np.concatenate(clinics)))
    n, nh = a.clinics, a.clinics - 1
    reserve, pool = pool[:150 * n].reshape(3, n, 50), pool[150 * n:]
    hold, pool = pool[:300 * nh].reshape(nh, 300), pool[300 * nh:]
    poison, ev = pool[:1000], pool[1000:]
    work = tempfile.mkdtemp(prefix="masked_tool_")
    run = Run(work, n, K, a.pq)
    rec = {"dataset": a.dataset, "regime": a.regime, "seed": a.seed, "clinics": n, "pq": a.pq, "d": d, "K": K,
           "tasks": []}

    def feats(r, idx_list):
        out = []
        for i, idx in enumerate(idx_list):
            if idx is None:
                out.append(None)
                continue
            p = os.path.join(work, f"f{i}_{r}.npz")
            lab = y[idx] if not (r == 9 and i == n - 1) else (y[idx] + 1) % K
            np.savez(p, X=F[idx], y=lab, classes=np.array([f"c{k}" for k in range(K)]))
            out.append(p)
        return out

    try:
        rec["clinic_tool_key_substitution"] = clinic_tool_substitution(work, F, y, [T[i][0] for i in range(n)], K, d)
        print(json.dumps(rec["clinic_tool_key_substitution"]), flush=True)
        run.setup(d, rec)
        if "forged_ed25519_box_key" in rec:
            print(json.dumps(rec["forged_ed25519_box_key"]), flush=True)
        cons = json.load(open(os.path.join(run.cons, "consortium.json")))
        B, slots = cons["masked_solve"]["block"], cons["masked_solve"]["slots"]
        rec["rotation_keys_MiB"] = os.path.getsize(os.path.join(run.cons, "mhe_gk.bin")) / 2 ** 20
        Gp, Cp, Np = np.zeros((d, d)), np.zeros((d, K)), np.zeros(K)
        for t in range(DMP.TASKS):
            r = t + 1
            for i in range(n):
                idx = T[i][t]
                G, C = client_stats(feature_map(F[idx]), y[idx], K)
                Gp, Cp, Np = Gp + G, Cp + C, Np + np.bincount(y[idx], minlength=K)
            t0, before = time.perf_counter(), dict(run.times)
            run.encrypt(r, feats(r, [T[i][t] for i in range(n)]))
            outs = run.drive(r)
            if any(rc != 0 for rc, _ in outs):
                raise RuntimeError(f"honest round {r} refused: {outs}")
            task = {"round": r, "images": int(Np.sum()), **check_model(run.models(), Gp, Cp, Np, F, y, ev),
                    "wall_s": time.perf_counter() - t0,
                    "times_s": {k: run.times[k] - before.get(k, 0.0) for k in run.times},
                    "update_MiB": os.path.getsize(os.path.join(run.cons, "rounds", str(r), "upd_0.npz")) / 2 ** 20}
            rec["tasks"].append(task)
            print(json.dumps({k: v for k, v in task.items() if k != "times_s"}), flush=True)
        W3, b3 = run.models()[0]["W"], run.models()[0]["b"]
        # round 4: Z substitution
        run.encrypt(4, None)
        rd4 = os.path.join(run.cons, "rounds", "4")
        run.drive(4, until=lambda: all(os.path.exists(os.path.join(rd4, f"z_{i}.npz")) for i in range(n)))
        _forge_z(run, 4, d, K, B, slots)
        rc, out = run.step(4)[0]
        rec["z_substitution"] = {"server_refused": rc != 0 and "encryptions of z differ" in out,
                                 "sz_published": os.path.exists(os.path.join(rd4, "sz.npz")), "message": out[-300:]}
        # round 5: ciphertext cancellation
        run.encrypt(5, None)
        _forge_cancel(run, 5)
        run.drive(5)
        outs = run.step(5)[1:]
        rec["cancellation"] = {"clinics_refused": sum(rc != 0 and "do not decrypt to the masked solve" in o
                                                      for rc, o in outs), "clinics": n}
        # round 6: honest, no new images
        run.encrypt(6, None)
        outs = run.drive(6)
        ms = run.models()
        rec["after_attacks"] = {"completed": all(rc == 0 for rc, _ in outs),
                                "max_rel_dev_W_vs_task3": float(np.abs(ms[0]["W"] - W3).max() / np.abs(W3).max()),
                                "max_abs_dev_b_vs_task3": float(np.abs(ms[0]["b"][np.isfinite(b3)]
                                                                       - b3[np.isfinite(b3)]).max())}
        # round 7: clinic 0 isolated by empty updates of all others
        run.encrypt(7, feats(7, [reserve[0, 0]] + [None] * (n - 1)))
        outs = run.drive(7)
        rec["isolation"] = {"clinic0_refused": outs[1][0] != 0 and "would be (nearly) isolated" in outs[1][1],
                            "message": outs[1][1][-300:]}
        # round 8: negative counts
        run.encrypt(8, feats(8, [reserve[1, i] for i in range(n - 1)] + [None]), only=range(n - 1))
        _forge_negative_counts(run, 8, d, K, B, slots, cons)
        refused = set()
        for _ in range(4):
            for i, (rc, o) in enumerate(run.step(8)[1:n]):
                if rc != 0 and "negative counts" in o:
                    refused.add(i)
            if len(refused) == n - 1:
                break
        rec["negative_counts"] = {"honest_clinics_refused": len(refused), "honest_clinics": n - 1}
        # round 9: label-flipping poisoning; honest clinics decide with their hold-out images
        hp = []
        for i in range(nh):
            hp.append(os.path.join(work, f"hold{i}.npz"))
            np.savez(hp[-1], X=F[hold[i]], y=y[hold[i]], classes=np.array([f"c{k}" for k in range(K)]))
        prev = [(m["W"], m["b"]) for m in run.models()]
        run.encrypt(9, feats(9, [reserve[2, i] for i in range(n - 1)] + [poison]))
        outs = run.drive(9, holdouts=hp + [None])
        ms = run.models()
        pois = {"completed": all(rc == 0 for rc, _ in outs), "clinics": []}
        acc = lambda W, b: float(((F[ev] @ W + b).argmax(1) == y[ev]).mean())  # noqa: E731
        for i in range(nh):
            m = ms[i]
            Wl, bl = lda_weights(*[np.load(os.path.join(run.states[i], "masked_own_cum.npz"))[k]
                                   for k in ("G", "C", "N")], shrink=DMP.SHRINK)
            pois["clinics"].append({"kept": str(m["source"]), "holdout_acc_joint": float(m["holdout_acc_joint"]),
                                    "holdout_acc_local": float(m["holdout_acc_local"]),
                                    "eval_acc_joint": acc(m["W_joint"], m["b_joint"]), "eval_acc_local": acc(Wl, bl),
                                    "eval_acc_kept": acc(m["W"], m["b"]),
                                    "eval_acc_before_round": acc(*prev[i])})
        rec["poisoning"] = pois
        print(json.dumps({k: rec[k] for k in ("z_substitution", "cancellation", "after_attacks", "isolation",
                                              "negative_counts", "poisoning")}), flush=True)
        # round 10: the server substitutes the collective public key, then the consortium description
        good = open(os.path.join(run.cons, "mhe_cpk.bin"), "rb").read()
        shutil.copy(os.path.join(evil_key(work, run.cons), "mhe_cpk.bin"), os.path.join(run.cons, "mhe_cpk.bin"))
        f10 = feats(10, [reserve[0, 1]] * n)
        res = [run.call("attacks", "clinic_masked.py", "encrypt", "--dir", run.cons, "--state", st, "--round", 10,
                        "--features", f10[i], check=False) for i, st in enumerate(run.states)]
        with open(os.path.join(run.cons, "mhe_cpk.bin"), "wb") as fh:
            fh.write(good)
        cj = os.path.join(run.cons, "consortium.json")
        keep = open(cj, "rb").read()
        c = json.loads(keep)
        c["pairmask"] = False
        with open(cj, "w", encoding="utf-8") as fh:
            json.dump(c, fh)
        res2 = [run.call("attacks", "clinic_masked.py", "encrypt", "--dir", run.cons, "--state", st, "--round", 11,
                         "--features", f10[i], check=False) for i, st in enumerate(run.states)]
        with open(cj, "wb") as fh:
            fh.write(keep)
        rec["key_substitution"] = {
            "clinics_refused": sum(rc != 0 and "INVALID collective public key" in o for rc, o in res),
            "description_change_refused": sum(rc != 0 and "INVALID consortium.json" in o for rc, o in res2),
            "updates_written": sum(os.path.exists(os.path.join(run.cons, "rounds", r, f"upd_{i}.npz"))
                                   for r in ("10", "11") for i in range(n))}
        rec["times_s"] = run.times
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({k: rec[k] for k in ("key_substitution",) if k in rec}), flush=True)
    prev = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {}
    prev[f"{a.dataset}|{a.regime}|{a.seed}|{a.clinics}|{'pq' if a.pq else 'x25519'}"] = rec
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=1)


if __name__ == "__main__":
    main()
