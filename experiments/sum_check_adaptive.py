"""Adaptive attacks on the sum check (sum_check amendment 3): the attacking clinic forges G as well as C.

One repetition, as experiments/sum_check_sim.py: N clinics of 150 training and 100 hold-out images, 1000 test images.
Clinic N-1 sends C' = 2 x C of its images with labels y -> (y+1) mod K and one of
    boost2_flip   its true G (the attack of E2; control)
    indef_s       G' = G_a + s n_a (P/r - Q/(d-r)), P the projector on the span of C' (rank r), Q = I - P (trace kept)
    reshape_b     G' = (1-b) G_a + b n_a P/r (positive semidefinite, trace kept)
    dup           its images twice: G' = 2 G_a, C' as above, declared 300 (consistent statistics)
Clinic 0 judges the sum with the new check (core/sumcheck.check_sum), the old one (psd=False) and its hold-out rule.
V4: honest sums with fewer images than dimensions (3 x 100 or 5 x 70) plus symmetric noise of sd 1e-6 on G and C.

    FCL_PROFILE=v2 python experiments/sum_check_adaptive.py --datasets pathmnist bloodmnist --reps 50 --seed 9500 \
        --out results/deep_prompts/sum_check_adaptive_dev.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import sum_check_sim as SS  # noqa: E402,I001

from core.acceptance import paired_worse  # noqa: E402
from core.analytic import client_stats, feature_map  # noqa: E402
from core.sumcheck import check_sum  # noqa: E402

N_TR, N_HO, N_TE, TOL = SS.N_TR, SS.N_HO, SS.N_TE, SS.TOL
INDEF = (0.5, 1.0, 2.0)
RESHAPE = (0.5, 0.9)
SMALL = {3: 100, 5: 70}
NOISE = 1e-6


def span_projector(C):
    U, s, _ = np.linalg.svd(C, full_matrices=False)
    U = U[:, s > 1e-9 * s.max()]
    return U @ U.T, U.shape[1]


def one(z, K, rng, N):
    F, y = z["F"], z["y"].astype(int).ravel()
    pick = rng.choice(len(y), N_TE + N * (N_TR + N_HO), replace=False)
    Ft, yt = feature_map(F[pick[:N_TE]].astype(np.float64)), y[pick[:N_TE]]
    Fm, ym = feature_map(F[pick[N_TE:]].astype(np.float64)), y[pick[N_TE:]]
    st, ho = [], []
    for c in range(N):
        a = c * (N_TR + N_HO)
        st.append(client_stats(Fm[a:a + N_TR], ym[a:a + N_TR], K))
        ho.append((Fm[a + N_TR:a + N_TR + N_HO], ym[a + N_TR:a + N_TR + N_HO]))
    a = (N - 1) * (N_TR + N_HO)
    Xa, ya = Fm[a:a + N_TR], ym[a:a + N_TR]
    Ga, _ = st[-1]
    _, Cf = client_stats(Xa, (ya + 1) % K, K)
    Cb = 2.0 * Cf
    d = Ga.shape[0]
    P, r = span_projector(Cb)
    Q = np.eye(d) - P
    na = float(np.trace(Ga))
    Go = sum(s[0] for s in st[:-1])
    Co = sum(s[1] for s in st[:-1])
    tot = N * N_TR
    G0, C0 = st[0]
    own_ho = SS.ridge_correct(G0, C0, *ho[0])
    own_te = SS.ridge_correct(G0, C0, Ft, yt).mean()
    cases = {"honest": (Go + Ga, Co + st[-1][1], tot), "boost2_flip": (Go + Ga, Co + Cb, tot)}
    for s in INDEF:
        cases[f"indef{s:g}"] = (Go + Ga + s * na * (P / r - Q / (d - r)), Co + Cb, tot)
    for b in RESHAPE:
        cases[f"reshape{b:g}"] = (Go + (1 - b) * Ga + b * na * P / r, Co + Cb, tot)
    cases["dup"] = (Go + 2 * Ga, Co + Cb, tot + N_TR)
    out = []
    for name, (G, C, n) in cases.items():
        ok, info = check_sum(G, C, n)
        ok_old = check_sum(G, C, n, psd=False)[0]
        jo = SS.ridge_correct(G, C, *ho[0])
        rej_ho = bool(paired_worse(own_ho, jo, TOL, 0.0)[0])
        out.append({"case": name, "check_rejects": not ok, "old_check_rejects": not ok_old, "psd_ok": info["psd_ok"],
                    "lambda_min": info["lambda_min"], "ratio_quad": info["ratio_quad"],
                    "ratio_col": info["ratio_col_norm"], "holdout_rejects": rej_ho,
                    "test_gap": float(SS.ridge_correct(G, C, Ft, yt).mean() - own_te)})
    # V4: honest, fewer images than dimensions, absolute noise
    m = SMALL[N]
    Gs = sum(client_stats(Fm[c * (N_TR + N_HO):c * (N_TR + N_HO) + m], ym[c * (N_TR + N_HO):c * (N_TR + N_HO) + m],
                          K)[0] for c in range(N))
    Cs = sum(client_stats(Fm[c * (N_TR + N_HO):c * (N_TR + N_HO) + m], ym[c * (N_TR + N_HO):c * (N_TR + N_HO) + m],
                          K)[1] for c in range(N))
    E = rng.normal(0.0, NOISE, (d, d))
    Gn = Gs + (E + E.T) / np.sqrt(2)
    Cn = Cs + rng.normal(0.0, NOISE, Cs.shape)
    v4 = {"new_ok": check_sum(Gn, Cn, N * m)[0], "old_ok": check_sum(Gn, Cn, N * m, psd=False)[0],
          "new_ok_no_noise": check_sum(Gs, Cs, N * m)[0]}
    return out, v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--clinics", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"settings": vars(a), "rows": {}, "v4": {}}
    for di, flag in enumerate(a.datasets):
        z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
        K = int(z["y"].max()) + 1
        for N in a.clinics:
            rng = np.random.default_rng(a.seed + 1000 * di + N)
            reps = [one(z, K, rng, N) for _ in range(a.reps)]
            rows = [r for o, _ in reps for r in o]
            summ = {}
            for case in dict.fromkeys(r["case"] for r in rows):
                rr = [r for r in rows if r["case"] == case]
                chk = np.array([r["check_rejects"] for r in rr])
                old = np.array([r["old_check_rejects"] for r in rr])
                hol = np.array([r["holdout_rejects"] for r in rr])
                gap = np.array([r["test_gap"] for r in rr])
                harm = gap < -TOL
                summ[case] = {"n": len(rr), "check_reject": float(chk.mean()), "old_check_reject": float(old.mean()),
                              "psd_fail": float(np.mean([not r["psd_ok"] for r in rr])),
                              "lambda_min_min": float(np.min([r["lambda_min"] for r in rr])),
                              "holdout_reject": float(hol.mean()), "harmful": float(harm.mean()),
                              "test_gap_mean": float(gap.mean()),
                              "harmful_missed_by_both": float((harm & ~chk & ~hol).mean()),
                              "harmful_missed_by_old_and_holdout": float((harm & ~old & ~hol).mean()),
                              "ratio_quad_max": float(np.max([r["ratio_quad"] for r in rr])),
                              "ratio_col_max": float(np.max([r["ratio_col"] for r in rr]))}
            v4 = [v for _, v in reps]
            res["rows"][f"{flag}|N{N}"] = summ
            res["v4"][f"{flag}|N{N}"] = {"images": N * SMALL[N], "noise_sd": NOISE, "n": len(v4),
                                         "new_pass": float(np.mean([v["new_ok"] for v in v4])),
                                         "old_pass": float(np.mean([v["old_ok"] for v in v4])),
                                         "new_pass_no_noise": float(np.mean([v["new_ok_no_noise"] for v in v4]))}
            print(flag, N, json.dumps({k: (round(v["check_reject"], 3), round(v["old_check_reject"], 3),
                                           round(v["harmful_missed_by_both"], 3)) for k, v in summ.items()}),
                  json.dumps(res["v4"][f"{flag}|N{N}"]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
