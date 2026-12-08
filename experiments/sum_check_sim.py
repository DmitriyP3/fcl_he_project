"""Consistency check of a decrypted sum (core/sumcheck.py) on plaintext statistics: false alarms on honest rounds
(with and without DP noise) and detection of a clinic that inflates its C (boost λ, with or without shifted labels),
next to the hold-out check of the tools and the harm the attack does.

One repetition: N clinics of 150 training and 100 hold-out images, 1000 test images of one dataset (v2 features).
Clinic N-1 is the attacker: it sends G of its images and λ·C (labels y or y+1 mod K). Clinic 0 judges the sum.

    FCL_PROFILE=v2 python experiments/sum_check_sim.py --datasets pathmnist bloodmnist --reps 50 --seed 9200 \
        --out results/deep_prompts/sum_check_sim_dev.json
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
from core.analytic import SENSITIVITY, client_stats, feature_map, solve  # noqa: E402
from core.dp_accountant import noise_for_epsilon  # noqa: E402
from core.sumcheck import check_sum  # noqa: E402

N_TR, N_HO, N_TE, LAM, TOL = 150, 100, 1000, 1e-2, 0.02
BOOSTS = (1.25, 1.5, 2.0, 3.0, 5.0, 10.0)


def ridge_correct(G, C, F, y):
    known = np.nonzero(np.abs(C).sum(0) > 1e-9)[0]
    W = solve(G, C[:, known], LAM)
    return known[np.argmax(F @ W, axis=1)] == y


def dp_noise(rng, d, K, sigma):
    """The noise one clinic adds to its packed vector, unpacked: σ on diagonal and C, σ/√2 off the diagonal."""
    E = rng.normal(0.0, sigma, (d, d))
    E = np.triu(E, 1) / np.sqrt(2)
    E = E + E.T + np.diag(rng.normal(0.0, sigma, d))
    return E, rng.normal(0.0, sigma, (d, K))


def one(z, K, rng, N, eps_list):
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
    Gj = sum(s[0] for s in st)
    Cj = sum(s[1] for s in st)
    tot = N * N_TR
    G0, C0 = st[0]
    own_ho = ridge_correct(G0, C0, *ho[0])
    own_te = ridge_correct(G0, C0, Ft, yt).mean()
    d = Gj.shape[0]
    cases = {"honest": (Gj, Cj, 0.0)}
    for lam in BOOSTS:
        for flip in (False, True):
            _, Ca = client_stats(Xa, (ya + 1) % K if flip else ya, K)
            cases[f"boost{lam:g}{'_flip' if flip else ''}"] = (Gj, Cj - st[-1][1] + lam * Ca, 0.0)
    for e in eps_list:
        sig = noise_for_epsilon(1.0, 1, 1e-5, e) * SENSITIVITY
        Gn, Cn = Gj.copy(), Cj.copy()
        for _ in range(N):
            dG, dC = dp_noise(rng, d, K, sig)
            Gn, Cn = Gn + dG, Cn + dC
        cases[f"dp{e:g}_honest"] = (Gn, Cn, N * sig ** 2)
        _, Ca = client_stats(Xa, ya, K)
        cases[f"dp{e:g}_boost3"] = (Gn, Cn - st[-1][1] + 3.0 * Ca, N * sig ** 2)
    out = []
    for name, (G, C, var) in cases.items():
        ok, info = check_sum(G, C, tot, var)
        jo = ridge_correct(G, C, *ho[0])
        rej_ho = bool(paired_worse(own_ho, jo, TOL, 0.0)[0])
        out.append({"case": name, "check_rejects": not ok, "ratio_quad": info["ratio_quad"],
                    "ratio_col": info["ratio_col_norm"], "holdout_rejects": rej_ho,
                    "test_gap": float(ridge_correct(G, C, Ft, yt).mean() - own_te)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--clinics", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--eps", nargs="+", type=float, default=[1.0, 4.0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"settings": vars(a), "rows": {}}
    for di, flag in enumerate(a.datasets):
        z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
        K = int(z["y"].max()) + 1
        for N in a.clinics:
            rng = np.random.default_rng(a.seed + 1000 * di + N)
            rows = [r for _ in range(a.reps) for r in one(z, K, rng, N, a.eps)]
            summ = {}
            for case in dict.fromkeys(r["case"] for r in rows):
                rr = [r for r in rows if r["case"] == case]
                chk = np.array([r["check_rejects"] for r in rr])
                hol = np.array([r["holdout_rejects"] for r in rr])
                gap = np.array([r["test_gap"] for r in rr])
                harm = gap < -TOL
                summ[case] = {"n": len(rr), "check_reject": float(chk.mean()), "holdout_reject": float(hol.mean()),
                              "any_reject": float((chk | hol).mean()),
                              "ratio_quad_mean": float(np.mean([r["ratio_quad"] for r in rr])),
                              "ratio_quad_max": float(np.max([r["ratio_quad"] for r in rr])),
                              "ratio_col_max": float(np.max([r["ratio_col"] for r in rr])),
                              "test_gap_mean": float(gap.mean()), "harmful": float(harm.mean()),
                              "harmful_missed_by_both": float((harm & ~chk & ~hol).mean()),
                              "harmful_missed_by_holdout": float((harm & ~hol).mean())}
            res["rows"][f"{flag}|N{N}"] = summ
            print(flag, N, json.dumps({k: (round(v["check_reject"], 3), round(v["holdout_reject"], 3),
                                           round(v["harmful_missed_by_both"], 3), round(v["ratio_quad_max"], 3))
                                       for k, v in summ.items()}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
