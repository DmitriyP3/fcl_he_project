"""Hold-out acceptance rule on plaintext statistics (tool_guard amendment 2): how often an honest joint model is
rejected (false rejection) and how often a poisoned one is kept, for the old rule (acc_joint < acc_own - tol) and the
paired test of core/acceptance.py. Decryption is exact to 1e-9 (tool_guard T1), so the decision depends on the
statistics alone; this measures it over many rounds instead of a handful.

One repetition: N clinics, each with 150 training and 100 hold-out images of one dataset (v2 features); the honest
joint model is the sum of all clinics' statistics; the poisoned one adds a clinic with m x (honest images) images
whose labels are shifted y -> (y+1) mod K (m in --poison). Both classifiers of the tools: ridge (clinic_tool, the
browser app) and LDA (clinic_masked).

    FCL_PROFILE=v2 python experiments/holdout_rule_sim.py --datasets octmnist organcmnist --reps 300 --seed 9100 \
        --out results/deep_prompts/holdout_rule_sim.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.acceptance import paired_worse  # noqa: E402
from core.analytic import client_stats, feature_map, lda_weights, solve  # noqa: E402

N_TR, N_HO, N_TE, LAM, SHRINK, TOL = 150, 100, 1000, 1e-2, 0.1, 0.02
ZS = (0.0, 1.0, 1.64, 2.33, 3.09)       # z = 0 is the earlier rule acc_joint < acc_own - tol


def ridge_correct(G, C, F, y):
    known = np.nonzero(np.abs(C).sum(0) > 1e-9)[0]
    W = solve(G, C[:, known], LAM)
    return known[np.argmax(F @ W, axis=1)] == y


def lda_correct(G, C, n, F, y):
    W, b = lda_weights(G, C, n, shrink=SHRINK)
    return np.argmax(F @ W + b, axis=1) == y


def one(z, K, rng, N, poison):
    F, y = z["F"], z["y"].astype(int).ravel()
    pick = rng.choice(len(y), N_TE + N * (N_TR + N_HO) + int(max(poison) * N * N_TR), replace=False)
    Ft, yt = feature_map(F[pick[:N_TE]].astype(np.float64)), y[pick[:N_TE]]
    pick = pick[N_TE:]
    Fm = feature_map(F[pick].astype(np.float64))
    yy = y[pick]
    st, ho = [], []
    for c in range(N):
        a = c * (N_TR + N_HO)
        Xc, yc = Fm[a:a + N_TR], yy[a:a + N_TR]
        G, C = client_stats(Xc, yc, K)
        st.append((G, C, np.bincount(yc, minlength=K).astype(float)))
        ho.append((Fm[a + N_TR:a + N_TR + N_HO], yy[a + N_TR:a + N_TR + N_HO]))
    rest = Fm[N * (N_TR + N_HO):], (yy[N * (N_TR + N_HO):] + 1) % K
    Gj, Cj, nj = (sum(s[i] for s in st) for i in range(3))
    out = []
    for c in range(N):
        Fh, yh = ho[c]
        G, C, n = st[c]
        own = {"ridge": ridge_correct(G, C, Fh, yh), "lda": lda_correct(G, C, n, Fh, yh)}
        own_test = {"ridge": ridge_correct(G, C, Ft, yt).mean(), "lda": lda_correct(G, C, n, Ft, yt).mean()}
        models = {"honest": (Gj, Cj, nj)}
        for m in poison:
            k = int(m * N * N_TR)
            Gp, Cp = client_stats(rest[0][:k], rest[1][:k], K)
            models[f"poison_{m:g}"] = (Gj + Gp, Cj + Cp, nj + np.bincount(rest[1][:k], minlength=K))
        for name, (G2, C2, n2) in models.items():
            for clf in ("ridge", "lda"):
                jo = ridge_correct(G2, C2, Fh, yh) if clf == "ridge" else lda_correct(G2, C2, n2, Fh, yh)
                jt = (ridge_correct(G2, C2, Ft, yt) if clf == "ridge" else lda_correct(G2, C2, n2, Ft, yt)).mean()
                row = {"model": name, "clf": clf, "old_reject": bool(jo.mean() < own[clf].mean() - TOL),
                       "test_own": float(own_test[clf]), "test_joint": float(jt)}
                for zz in ZS:
                    row[f"reject_z{zz:g}"] = bool(paired_worse(own[clf], jo, TOL, zz)[0])
                out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--clinics", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--poison", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"settings": vars(a), "rows": {}}
    for di, flag in enumerate(a.datasets):
        z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
        K = int(z["y"].max()) + 1
        for N in a.clinics:
            rng = np.random.default_rng(a.seed + 1000 * di + N)
            rows = [r for _ in range(a.reps) for r in one(z, K, rng, N, a.poison)]
            summ = {}
            for key in sorted({f"{r['model']}|{r['clf']}" for r in rows}):
                rr = [r for r in rows if f"{r['model']}|{r['clf']}" == key]
                gap = np.array([r["test_joint"] - r["test_own"] for r in rr])     # what the joint model is worth
                s = {"n": len(rr), "test_gap_mean": float(gap.mean()), "test_gap_min": float(gap.min())}
                for zz in ZS:
                    rej = np.array([r[f"reject_z{zz:g}"] for r in rr])
                    # loss on the test set against the own-data model after the decision (keep own if rejected)
                    loss = np.where(rej, 0.0, -gap)
                    s[f"z{zz:g}"] = {"reject_rate": float(rej.mean()), "loss_mean": float(loss.mean()),
                                     "loss_max": float(loss.max()),
                                     "missed_gain_mean": float(np.where(rej, gap, 0).mean())}
                summ[key] = s
            res["rows"][f"{flag}|N{N}"] = summ
            print(flag, N, json.dumps({k: {z: round(v[z]["reject_rate"], 3) for z in v if z.startswith("z")}
                                       for k, v in summ.items()}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
