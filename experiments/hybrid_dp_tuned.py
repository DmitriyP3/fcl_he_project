"""The one-shot part of the hybrid under DP with the tuning method 2 has (post hoc, review 8).

Under DP the hybrid's LDA from the noisy frozen sums uses a fixed ridge term; method 2 under DP instead lets every
clinic mix its own exact statistics with the decrypted sum of the others, S_own + beta (S - S_own_noisy), and choose
beta and the ridge strength on its own validation images (core.analytic, personal=True with lam_grid). This script
applies that rule to the stored runs of experiments/hybrid_privacy.py: the dumps keep every clinic's noisy share of
the frozen sums (dp_own_noisy_frozen_sums), so the others' noisy sum is the total minus the clinic's own share. It
is post-processing of the DP release with the clinic's own data: no privacy cost and no new release.

For every clinic: beta in (0, 0.25, 0.5, 0.75, 1), lambda_0 in (1e-3, 1e-2, 1e-1, 1, 10); ridge
W = (G_own + beta G_others + (lambda_0 + beta * 2 sigma sqrt(d)) I)^-1 (C_own + beta C_others), sigma the noise of
the others' sum per entry; the pair with the best accuracy on the clinic's validation images (ties: the larger
beta, then the first lambda). beta = 0 is the clinic alone with lambda chosen on validation (also reported).

    python experiments/hybrid_dp_tuned.py --runs results/deep_prompts/hybrid_privacy_dp_tuned.json \\
        --dump results/deep_prompts/scores_hybrid_privacy_dp_tuned --out results/deep_prompts/hybrid_dp_tuned.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.analytic import SENSITIVITY_LDA, feature_map, unpack  # noqa: E402

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def faa(d, pred):
    ok = pred == d["test_y"]
    seg = d["test_clinic"].astype(int) * 100 + d["test_task"].astype(int)
    return float(np.mean([ok[seg == s].mean() for s in np.unique(seg)]))


def main():
    import deep_prompts
    import hybrid_privacy  # noqa: F401  (registers the setups with more clinics)
    import torch
    from deep_prompts import SETUPS, cd_task, load_split
    from l2p_real import DEV, Backbone, _index_clients

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, default=3)
    a = ap.parse_args()
    deep_prompts.TEST_SET = "confirm"
    runs = json.load(open(a.runs, encoding="utf-8"))
    files = sorted(glob.glob(os.path.join(a.dump, "*_eps_*_seed_*.npz")))
    todo = []
    for f in files:
        m = re.match(r"(.+)_eps_([0-9.]+)_seed_(\d+)\.npz$", os.path.basename(f))
        if m:
            todo.append((m.group(1), m.group(2), int(m.group(3)), f))
    bb = Backbone()
    data, val = {}, {}
    for fl in sorted({SETUPS[s]["flag"] for s, _, _, _ in todo}):
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(fl)
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        data[fl] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        val[fl] = (Iv_g, yv, bb.cls_features(Iv_g))
    out = {}
    for s, e, seed, f in todo:
        d = dict(np.load(f))
        if "dp_own_noisy_frozen_sums" not in d:
            continue
        key = f"{s}|hybrid_privacy|eps={e}|seed={seed}|test=confirm|design=full"
        r = runs[key]
        fl = SETUPS[s]["flag"]
        Qtr, Qte, Qv = data[fl][4], data[fl][5], val[fl][2]
        clients = _index_clients(SETUPS[s], seed, a.tasks, data, incremental="data")
        K = d["test_head"].shape[1]
        dim = Qtr.shape[1]
        shares = d["dp_own_noisy_frozen_sums"].astype(np.float64)
        total = shares.sum(0)
        sigma = r["noise_multiplier_sums"] * SENSITIVITY_LDA         # noise of the others' sum per packed entry
        pred_t = np.zeros(len(d["test_y"]), dtype=int)
        pred_a = np.zeros(len(d["test_y"]), dtype=int)
        pred_p1 = np.zeros(len(d["test_y"]), dtype=int)      # diagnostics: the others' data at full weight
        pred_r1 = np.zeros(len(d["test_y"]), dtype=int)
        chosen = []
        for i, (cd, _) in enumerate(clients):
            rows, ys = [], []
            for t in range(a.tasks):
                r_, y_ = cd_task(cd, t)
                rows.append(r_)
                ys.append(y_)
            F = feature_map(Qtr[torch.cat(rows)].double().cpu().numpy())
            Y = np.eye(K)[torch.cat(ys).cpu().numpy()]
            Go, Co = F.T @ F, F.T @ Y
            oth = total - shares[i]
            Gx, Cx = unpack(oth[:-K], dim, K)
            mv = d["val_clinic"] == i
            Fv = feature_map(Qv[torch.from_numpy(d["val_row"][mv].astype(np.int64)).to(DEV)].double().cpu().numpy())
            yv_ = d["val_y"][mv].astype(int)
            mt = d["test_clinic"] == i
            Ft = feature_map(Qte[torch.from_numpy(d["test_row"][mt].astype(np.int64)).to(DEV)].double().cpu().numpy())
            best, best0 = None, None
            for beta in sorted(BETAS, reverse=True):
                for lam0 in LAMS:
                    lam = lam0 + beta * 2.0 * sigma * np.sqrt(dim)
                    W = np.linalg.solve(Go + beta * Gx + lam * np.eye(dim), Co + beta * Cx)
                    acc = float(((Fv @ W).argmax(1) == yv_).mean()) if len(yv_) else 0.0
                    if best is None or acc > best[0] + 1e-12:
                        best = (acc, beta, lam0, W)
                    if beta == 0.0 and (best0 is None or acc > best0[0] + 1e-12):
                        best0 = (acc, lam0, W)
            # prototypes: cosine to the class means C_own + beta C_others; they use no G and suffer less from the
            # noise (method 2 under DP uses them too); chosen on the same validation images
            for beta in sorted(BETAS, reverse=True):
                M = Co + beta * Cx
                M = M / (np.linalg.norm(M, axis=0, keepdims=True) + 1e-12)
                acc = float(((Fv @ M).argmax(1) == yv_).mean()) if len(yv_) else 0.0
                if acc > best[0] + 1e-12:
                    best = (acc, beta, "proto", M)
            chosen.append((best[1], best[2]))
            M1 = (Co + Cx) / (np.linalg.norm(Co + Cx, axis=0, keepdims=True) + 1e-12)
            pred_p1[mt] = (Ft @ M1).argmax(1)
            r1 = max(((float(((Fv @ (W_ := np.linalg.solve(Go + Gx + (l0 + 2.0 * sigma * np.sqrt(dim)) * np.eye(dim),
                                                            Co + Cx))).argmax(1) == yv_).mean()), W_) for l0 in LAMS),
                     key=lambda x: x[0])
            pred_r1[mt] = (Ft @ r1[1]).argmax(1)
            pred_t[mt] = (Ft @ best[3]).argmax(1)
            pred_a[mt] = (Ft @ best0[2]).argmax(1)
        out[key] = {"FAA_tuned": faa(d, pred_t), "FAA_alone_val": faa(d, pred_a), "beta_lambda": chosen,
                    "FAA_proto_full": faa(d, pred_p1), "FAA_ridge_full": faa(d, pred_r1),
                    "FAA_local_lda": r.get("FAA_local_lda"), "FAA_mixture": r.get("FAA_mixture"),
                    "n_clinics": len(clients)}
        print(f"{key}: tuned {out[key]['FAA_tuned']:.4f} alone (lambda by validation) {out[key]['FAA_alone_val']:.4f} "
              f"alone LDA {r.get('FAA_local_lda', float('nan')):.4f} hybrid {r.get('FAA_mixture', float('nan')):.4f} "
              f"proto (beta 1) {out[key]['FAA_proto_full']:.4f} ridge (beta 1) {out[key]['FAA_ridge_full']:.4f} "
              f"beta/lambda {chosen}", flush=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
