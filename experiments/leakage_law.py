"""Predicting the membership leakage of released sufficient statistics before any data is shared.

A participant of analytic FL that decrypts the summed statistics of the others holds
    G = sum_i f_i f_i^T  (second moments, n images)  and  per-class sums (first moments, n_k images of class k).
Attacks (Section III-F of the paper):
    second moments: leverage  s(x) = -x^T (G + lam I)^-1 x   (a member lowers its own leverage, Sherman-Morrison);
    first moments:  tracing   s(x) = (x - m)^T (mu_k - m), m = the attacker's own class mean (n_ref images).
Predictors, computed from public images of the modality only (no member, no released sum);
P3 (secondary): as P2 with the inverse Gram of n Gaussian surrogate images (see p3_gram).
    P0 (Gaussian)  AUC = Phi(d_lam^2 / (2 sqrt(d_2) n)),  r_i = e_i / (e_i + lam/n), d_lam = sum r_i, d_2 = sum r_i^2;
    P2 (plug-in)   h(x) = x^T B x for the public images, B = E[(G + lam I)^-1] from the deterministic equivalent
                   (Sigma_hat + z I)^-1 ~ (Sigma / (1 + delta) + z I)^-1,
                   delta = tr(Sigma (Sigma/(1+delta) + zI)^-1) / n;
                   members score h / (1 + h), non-members h, AUC between the two sets;
    PM (means)     AUC = Phi( tr S / sqrt(2 tr S^2 n (1 + n / n_ref)) ), S = within-class covariance.
Run:  FCL_PROFILE=v2 python experiments/leakage_law.py --out results/deep_prompts/leakage_law.json
      python experiments/leakage_law.py --stats results/deep_prompts/leakage_law.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import norm, rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core.analytic import feature_map  # noqa: E402

DATASETS = ["tissuemnist", "organamnist", "organcmnist", "organsmnist", "dermamnist", "octmnist"]
SEEDS = [301, 302, 303, 304, 305]
N_PUBLIC = 3000                 # public images of the modality: spectrum estimate
N_PLUGIN = 1000                 # of them, used as plug-in points
DIMS = [384, 64]                # 64: a public random projection (seeded), renormalised
NS_G = [50, 150, 300, 600, 1200, 2400, 4800]
LAMS = [0.01, 1.0, 10.0]
NS_M = [25, 50, 150, 300, 1000]
NREFS = [100, 500]
N_SPEC_M = 600                  # images of a class for its covariance
MAX_EVAL = 500                  # members / non-members scored in the Gram attack
MAX_EVAL_M = 300                # members / non-members scored in the tracing attack
MIN_SCORED = 500                # small n: independent draws are repeated until this many members are scored
TARGET = 0.55                   # design rule: smallest n with predicted worst-lambda AUC <= TARGET
N_GRID_RULE = np.unique(np.round(np.geomspace(50, 20000, 200)).astype(int))


def auc(score, lab):
    r = rankdata(score)
    n1 = int(lab.sum())
    n0 = len(lab) - n1
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def p0_gram(ev, n, lam):
    r = ev / (ev + lam / n)
    return float(norm.cdf(r.sum() ** 2 / (2 * np.sqrt((r ** 2).sum()) * n)))


def det_equiv(ev, U, n, z):
    """Deterministic equivalent of E[(Sigma_hat + z I)^-1], Sigma_hat a sample second moment of n images."""
    dl = 0.0
    for _ in range(2000):
        new = float((ev / (ev / (1 + dl) + z)).sum() / n)
        if abs(new - dl) < 1e-12:
            break
        dl = 0.5 * dl + 0.5 * new
    return (U / (ev / (1 + dl) + z)) @ U.T


def p2_gram(public, plug, n, lam):
    S = public.T @ public / len(public)
    ev, U = np.linalg.eigh(S)
    ev = np.clip(ev, 1e-12, None)
    B = det_equiv(ev, U, n, lam / n) / n
    h = np.einsum("ij,jk,ik->i", plug, B, plug)
    s = np.r_[-h / (1 + h), -h]
    lab = np.r_[np.ones(len(h)), np.zeros(len(h))].astype(int)
    return auc(s, lab)


def p3_gram(public, plug, n, lam, seed=0, reps=3):
    """Secondary: the inverse Gram from n Gaussian surrogate images with the public second moment (keeps the
    fluctuation of the inverse that the deterministic equivalent averages out); plug-in points as in P2."""
    S = public.T @ public / len(public)
    ev, U = np.linalg.eigh(S)
    L = U * np.sqrt(np.clip(ev, 0, None))
    out = []
    for r in range(reps):
        Z = np.random.default_rng([seed, r, n]).normal(size=(n, len(ev))) @ L.T
        A = np.linalg.inv(Z.T @ Z + lam * np.eye(len(ev)))
        h = np.einsum("ij,jk,ik->i", plug, A, plug)
        out.append(auc(np.r_[-h / (1 + h), -h], np.r_[np.ones(len(h)), np.zeros(len(h))].astype(int)))
    return float(np.mean(out))


def pm_means(S, n, nref):
    t1, t2 = np.trace(S), np.trace(S @ S)
    return float(norm.cdf(t1 / np.sqrt(2 * t2 * n * (1 + n / nref))))


def repeated(fn, n, cap, *args):
    """Mean AUC over ceil(MIN_SCORED / min(n, cap)) independent draws (small n would otherwise be noise-dominated)."""
    reps = int(np.ceil(MIN_SCORED / min(n, cap)))
    return float(np.mean([fn(*args) for _ in range(reps)]))


def measure_gram(pool, n, lam, rng):
    idx = rng.permutation(len(pool))
    ne = min(n, MAX_EVAL)
    M, N = pool[idx[:n]], pool[idx[n:n + ne]]
    Mc = M[rng.choice(n, ne, replace=False)]
    A = np.linalg.inv(M.T @ M + lam * np.eye(pool.shape[1]))
    X = np.vstack([Mc, N])
    lab = np.r_[np.ones(ne), np.zeros(ne)].astype(int)
    return auc(-np.einsum("ij,jk,ik->i", X, A, X), lab)


def measure_means(pool_k, n, nref, rng):
    idx = rng.permutation(len(pool_k))
    ne = min(n, MAX_EVAL_M)
    M, N = pool_k[idx[:n]], pool_k[idx[n:n + ne]]
    R = pool_k[idx[n + ne:n + ne + nref]]
    Mc = M[rng.choice(n, ne, replace=False)]
    m, mu = R.mean(0), M.mean(0)
    X = np.vstack([Mc, N])
    lab = np.r_[np.ones(ne), np.zeros(ne)].astype(int)
    return auc((X - m) @ (mu - m), lab)


def project(F, k):
    if k >= F.shape[1]:
        return F
    Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(F.shape[1], k)))
    return feature_map(F @ Q)


def rule_n(public, plug, target=TARGET):
    """Smallest n of N_GRID_RULE whose predicted worst-over-LAMS AUC is <= target (None if none)."""
    lo, hi = 0, len(N_GRID_RULE) - 1
    if max(p2_gram(public, plug, int(N_GRID_RULE[hi]), lam) for lam in LAMS) > target:
        return None
    while lo < hi:                       # predicted AUC decreases in n
        mid = (lo + hi) // 2
        if max(p2_gram(public, plug, int(N_GRID_RULE[mid]), lam) for lam in LAMS) <= target:
            hi = mid
        else:
            lo = mid + 1
    return int(N_GRID_RULE[lo])


def run(flag, seed):
    import decrypt_model_privacy as DMP
    F0, y0 = DMP.features(flag)
    o = np.random.default_rng(seed).permutation(len(F0))
    F0, y0 = F0[o], y0[o]
    out = {"dataset": flag, "seed": seed, "gram": [], "means": [], "rule": {}}
    for k in DIMS:
        F = project(F0, k)
        public, pool = F[:N_PUBLIC], F[N_PUBLIC:]
        plug = public[:N_PLUGIN]
        S = public.T @ public / len(public)
        ev = np.clip(np.linalg.eigvalsh(S), 1e-12, None)
        for n in NS_G:
            if n + min(n, MAX_EVAL) > len(pool):
                continue
            for lam in LAMS:
                rng = np.random.default_rng([seed, k, n, int(lam * 100)])
                out["gram"].append({"d": k, "n": n, "lam": lam,
                                    "measured": repeated(measure_gram, n, MAX_EVAL, pool, n, lam, rng),
                                    "p0": p0_gram(ev, n, lam), "p2": p2_gram(public, plug, n, lam),
                                    "p3": p3_gram(public, plug, n, lam, seed=seed),
                                    "p2_own1000": p2_gram(public[:N_PLUGIN], plug, n, lam)})
        if k == 384:
            nr = rule_n(public, plug)
            rec = {"n_star": nr}
            if nr is not None and nr + min(nr, MAX_EVAL) <= len(pool):
                rng = np.random.default_rng([seed, 999])
                rec["measured_worst"] = max(measure_gram(pool, nr, lam, rng) for lam in LAMS)
            out["rule"] = rec
        # first moments, per class with enough images: covariance from N_SPEC_M images of the class
        for c in np.unique(y0):
            Fc = F[y0 == c]
            spec, pool_c = Fc[:N_SPEC_M], Fc[N_SPEC_M:]
            Sc = np.cov(spec.T)
            for n in NS_M:
                for nref in NREFS:
                    if n + min(n, MAX_EVAL_M) + nref > len(pool_c):
                        continue
                    rng = np.random.default_rng([seed, k, int(c), n, nref])
                    out["means"].append({"d": k, "cls": int(c), "n": n, "nref": nref,
                                         "measured": repeated(measure_means, n, MAX_EVAL_M, pool_c, n, nref, rng),
                                         "pm": pm_means(Sc, n, nref)})
    return out


def _cells(runs, part, pred):
    """Average over seeds per cell (dataset, configuration): measured, predicted."""
    keyf = {"gram": ("d", "n", "lam"), "means": ("d", "cls", "n", "nref")}[part]
    cells = {}
    for r in runs:
        for e in r[part]:
            key = (r["dataset"],) + tuple(e[k] for k in keyf)
            cells.setdefault(key, []).append((r["seed"], e["measured"], e[pred]))
    return cells


def _mae_boot(runs, part, pred, n_boot=5000, seed=0):
    """MAE between the seed-averaged measured AUC and the prediction over cells (dataset x configuration);
    95 % interval by bootstrap over cells, stratified by dataset (cells are the units the predictor must cover)."""
    cells = _cells(runs, part, pred)
    keys = sorted(cells)
    err = {k: np.mean([m for _, m, _ in cells[k]]) - np.mean([p for _, _, p in cells[k]]) for k in keys}
    by_ds = {}
    for k in keys:
        by_ds.setdefault(k[0], []).append(abs(err[k]))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(float(np.mean(np.concatenate([rng.choice(v, len(v), replace=True) for v in by_ds.values()]))))
    ae = np.abs(list(err.values()))
    per_ds = {ds: {"mae": float(np.mean(v)), "max": float(np.max(v)), "cells": len(v)} for ds, v in by_ds.items()}
    return {"mae": float(np.mean(ae)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "signed_mean_meas_minus_pred": float(np.mean(list(err.values()))),
            "max_abs": float(np.max(ae)), "cells": len(keys), "per_dataset": per_ds}, boots


def stats(path):
    runs = json.load(open(path))["runs"]
    res = {}
    res["L1_gram_p2"], b2 = _mae_boot(runs, "gram", "p2")
    res["gram_p0"], _ = _mae_boot(runs, "gram", "p0")
    c0, c2 = _cells(runs, "gram", "p0"), _cells(runs, "gram", "p2")
    gain = {}
    for k in c2:          # per cell: |err P0| - |err P2|
        m = np.mean([x for _, x, _ in c2[k]])
        e0 = abs(m - np.mean([p for _, _, p in c0[k]]))
        gain.setdefault(k[0], []).append(e0 - abs(m - np.mean([p for _, _, p in c2[k]])))
    rng = np.random.default_rng(1)
    bd = [float(np.mean(np.concatenate([rng.choice(v, len(v), replace=True) for v in gain.values()])))
          for _ in range(5000)]
    res["L2_p0_minus_p2"] = {"mean": float(np.mean(np.concatenate(list(gain.values())))),
                             "ci95": [float(np.percentile(bd, 2.5)),
                                      float(np.percentile(bd, 97.5))]}
    res["L3_means_pm"], _ = _mae_boot(runs, "means", "pm")
    res["S2_gram_p3"], _ = _mae_boot(runs, "gram", "p3")
    # L4: the design rule
    rule = {}
    for r in runs:
        rule.setdefault(r["dataset"], []).append(r["rule"])
    l4 = {}
    for ds, recs in rule.items():
        ok = [x for x in recs if "measured_worst" in x]
        l4[ds] = {"n_star": [x["n_star"] for x in recs],
                  "measured_worst_mean": float(np.mean([x["measured_worst"] for x in ok])) if ok else None,
                  "testable": len(ok) == len(recs)}
    tested = [v for v in l4.values() if v["testable"]]
    res["L4_rule"] = {"per_dataset": l4, "testable": len(tested),
                      "held": sum(v["measured_worst_mean"] <= TARGET + 0.02 for v in tested)}
    # secondary: own 1000 images as the spectrum (conservative?)
    cells = _cells(runs, "gram", "p2_own1000")
    diffs = [np.mean([p for _, _, p in v]) - np.mean([m for _, m, _ in v]) for v in cells.values()]
    res["S1_own1000_conservative"] = {"share_pred_ge_meas_minus_0.02": float(np.mean(np.array(diffs) >= -0.02)),
                                      "mae": float(np.mean(np.abs(diffs)))}
    res["verdict"] = {
        "L1": res["L1_gram_p2"]["mae"] <= 0.02 and res["L1_gram_p2"]["ci95"][1] <= 0.025,
        "L2": res["L2_p0_minus_p2"]["ci95"][0] > 0,
        "L3": res["L3_means_pm"]["mae"] <= 0.03 and res["L3_means_pm"]["ci95"][1] <= 0.035,
        "L4": tested != [] and res["L4_rule"]["held"] >= len(tested) - 1,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--stats")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        out = a.stats.replace(".json", "_stats.json")
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps(res["verdict"]), "->", out)
        for k in ("L1_gram_p2", "gram_p0", "L3_means_pm", "S2_gram_p3"):
            print(k, "MAE %.4f CI [%.4f, %.4f] max %.3f cells %d" % (res[k]["mae"], *res[k]["ci95"], res[k]["max_abs"],
                                                                    res[k]["cells"]))
        print("L2", res["L2_p0_minus_p2"], "\nL4", json.dumps(res["L4_rule"]), "\nS1", res["S1_own1000_conservative"])
        return
    runs = []
    t0 = time.time()
    for flag in a.datasets:
        for s in a.seeds:
            runs.append(run(flag, s))
            print(f"{flag} seed {s} done ({time.time() - t0:.0f} s); rule {runs[-1]['rule']}", flush=True)
            json.dump({"runs": runs}, open(a.out, "w"))


if __name__ == "__main__":
    main()
