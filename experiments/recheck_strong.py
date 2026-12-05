"""Post hoc recheck of two leakage results with the strongest attacks the project now has (protocol
results/deep_prompts/recheck_strong_protocol.json, committed and pushed before the runs).

Part R - the decrypted sums (R0) of the attack-suite releases (part A: six datasets, seeds 211-220). The attack
suite took the strongest of the pre-specified attacks on the sums (leverage, ridge loss, tracing) as the
denominator of rho = (AUC_R1 - 1/2) / (AUC_R0 - 1/2). The calibrated leverage attack of gram_tracing
(s = -x^T (G + lam I)^-1 x / x^T B x, B the deterministic equivalent of E[(G + lam I)^-1] built from the
participant's public reference images) is stronger. It is run on the others' cumulative sums after the last task
and on their last-task increment (the members trained that task), worst over lam in {1e-4, 1e-2, 1}; the new R0 is
the larger of it and the old worst_R0_all; rho is recomputed with the stored R1 (worst_all) of the same runs.

Part W - the tracing attack on class sums. Predictor PM of leakage_law describes the unwhitened attack
s(x) = (x - m)^T (mu - m). A participant can whiten with an inverse covariance estimated from public images of the
class: s(x) = (x - m)^T W (mu - m), W = ((1 - a) S_pub + a tr(S_pub)/d I)^-1 (a = 0.1, 300 public images). PMW:
    AUC = Phi( T / sqrt(eta) ),   T = tr(A) / sqrt( 2 tr(A^2) n (1 + n / n_ref) ),   A = W S,
S the class covariance from the other 300 public images, eta one scale fitted by simulating the attack on those
same public images (sum of 100, reference of 100, 20 repetitions): eta = (T(100, 100) / Phi^-1(AUC_sim))^2.
Cells as in leakage_law (d = 384 and the public projection to 64; n in NS_M; n_ref in NREFS; every class with
enough images), new seeds; measured whitened and unwhitened AUC on the same draws.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import leakage_law as L  # noqa: E402

AS_DATASETS = ["tissuemnist", "organamnist", "organcmnist", "organsmnist", "dermamnist", "octmnist"]
AS_SEEDS = list(range(211, 221))          # the attack-suite part A releases
AS_DIR = os.path.join(ROOT, "results", "deep_prompts", "attack_suite")
LAMS_R = [1e-4, 1e-2, 1.0]
SEEDS_W = [341, 342, 343, 344, 345]       # new seeds for part W
SHRINK_W = 0.1
N_W, N_S = 300, 300                       # public images of the class: for W, for S and eta
ETA_N0, ETA_NREF, ETA_REPS = 100, 100, 20


# ---------------------------------------------------------------- part W
def shrunk_inv(P, a=SHRINK_W):
    S = np.cov(P.T)
    d = S.shape[0]
    return np.linalg.inv((1 - a) * S + a * np.trace(S) / d * np.eye(d))


def t_stat(A, n, nref):
    return float(np.trace(A) / np.sqrt(2 * np.trace(A @ A) * n * (1 + n / nref)))


def pmw_eta(spec_s, W, S, seed):
    """Scale of PMW from one simulated attack on public images of the class (members, non-members, reference)."""
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(ETA_REPS):
        i = rng.permutation(len(spec_s))
        M, N = spec_s[i[:ETA_N0]], spec_s[i[ETA_N0:2 * ETA_N0]]
        R = spec_s[i[2 * ETA_N0:2 * ETA_N0 + ETA_NREF]]
        X = np.vstack([M, N])
        lab = np.r_[np.ones(ETA_N0), np.zeros(ETA_N0)].astype(int)
        m, mu = R.mean(0), M.mean(0)
        a.append(L.auc((X - m) @ W @ (mu - m), lab))
    z = norm.ppf(float(np.clip(np.mean(a), 0.501, 0.999)))
    return (t_stat(W @ S, ETA_N0, ETA_NREF) / z) ** 2


def pmw_predict(W, S, eta, n, nref):
    return float(norm.cdf(t_stat(W @ S, n, nref) / np.sqrt(eta)))


def measure_pair(pool_k, W, n, nref, rng):
    """One draw as leakage_law.measure_means; AUC of the whitened and of the unwhitened tracing score."""
    idx = rng.permutation(len(pool_k))
    ne = min(n, L.MAX_EVAL_M)
    M, N = pool_k[idx[:n]], pool_k[idx[n:n + ne]]
    R = pool_k[idx[n + ne:n + ne + nref]]
    Mc = M[rng.choice(n, ne, replace=False)]
    m, mu = R.mean(0), M.mean(0)
    X = np.vstack([Mc, N])
    lab = np.r_[np.ones(ne), np.zeros(ne)].astype(int)
    return L.auc((X - m) @ W @ (mu - m), lab), L.auc((X - m) @ (mu - m), lab)


def run_w(flag, seed):
    import decrypt_model_privacy as DMP
    F0, y0 = DMP.features(flag)
    o = np.random.default_rng(seed).permutation(len(F0))
    F0, y0 = F0[o], y0[o]
    cells = []
    for k in L.DIMS:
        F = L.project(F0, k)
        for c in np.unique(y0):
            Fc = F[y0 == c]
            spec, pool_c = Fc[:L.N_SPEC_M], Fc[L.N_SPEC_M:]
            if len(spec) < L.N_SPEC_M:
                continue
            W = shrunk_inv(spec[:N_W])
            S = np.cov(spec[N_W:N_W + N_S].T)
            eta = pmw_eta(spec[N_W:N_W + N_S], W, S, seed=[seed, k, int(c)])
            Sc = np.cov(spec.T)
            for n in L.NS_M:
                for nref in L.NREFS:
                    if n + min(n, L.MAX_EVAL_M) + nref > len(pool_c):
                        continue
                    rng = np.random.default_rng([seed, k, int(c), n, nref, 7])
                    reps = int(np.ceil(L.MIN_SCORED / min(n, L.MAX_EVAL_M)))
                    pr = np.array([measure_pair(pool_c, W, n, nref, rng) for _ in range(reps)])
                    cells.append({"d": k, "cls": int(c), "n": n, "nref": nref, "eta": eta,
                                  "measured_w": float(pr[:, 0].mean()), "measured_plain": float(pr[:, 1].mean()),
                                  "pmw": pmw_predict(W, S, eta, n, nref), "pm": L.pm_means(Sc, n, nref)})
    return {"dataset": flag, "seed": seed, "cells": cells}


# ---------------------------------------------------------------- part R
def r0_calibrated(F, y, K, regime, seed):
    """Calibrated leverage on what the participant decrypts (the others' sums), with the public reference images of
    attack_suite.context; worst over LAMS_R of the cumulative sums and of the last-task increment."""
    import decrypt_model_mask as DM
    import decrypt_model_privacy as D
    import gram_tracing as GT
    fed = DM.rebuild(F, y, K, regime, seed)
    a_ = fed["a_"]
    others = [i for i in range(fed["nc"]) if i != a_]
    public = np.setdiff1d(fed["pool"], fed["non"])
    pr = np.random.default_rng(80_000 + seed).permutation(public)      # as attack_suite.context
    own_last = fed["T"][a_][-1]
    calib = pr[: min(len(own_last), len(pr) // 3)]
    ref = F[pr[len(calib):]]
    ev, U = GT.spectrum(ref)
    Gl, _, Nl = fed["cum"](others, D.TASKS)
    Gp, _, Np = fed["cum"](others, D.TASKS - 1)
    out = {"m_ref": int(len(ref))}
    for nm, G, n in (("cum", Gl, Nl.sum()), ("inc", Gl - Gp, Nl.sum() - Np.sum())):
        n = int(round(float(n)))
        for lam in LAMS_R:
            s = GT.calibrated_scores(G, fed["Fc"], GT.calib_matrix(ev, U, n, lam), lam)
            out[f"{nm}|{lam:g}"] = D.auc(s, fed["lab"])
    out["cal_worst"] = max(v for k, v in out.items() if "|" in k)
    return out


def load_as_runs():
    runs = {}
    for fn in sorted(os.listdir(AS_DIR)):
        if fn.startswith("A_") and fn.endswith(".json"):
            for r in json.load(open(os.path.join(AS_DIR, fn), encoding="utf-8"))["runs"]:
                runs[(r["dataset"], r["regime"], r["seed"])] = r
    return runs


# ---------------------------------------------------------------- statistics fixed in the protocol
def _boot(sett, fn, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.array([np.mean([fn(r) for r in v]) for v in sett.values()])
    bs = [np.mean([np.mean([fn(v[i]) for i in rng.integers(0, len(v), len(v))]) for v in sett.values()])
          for _ in range(n_boot)]
    return float(vals.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def stats_r(path, n_boot=5000):
    """RC1  mean over primary settings of (R0_cal - worst_R0_all): calibrated attack stronger if lower end > 0.
    RC2  rho_new = (worst_all - 1/2) / (max(worst_R0_all, R0_cal) - 1/2), wording rule of AS3 (upper end < 0.5
         'more than halves', interval containing 0.5 'about halves', lower end > 0.5 'reduces by less than half').
    Descriptive: per regime and dataset; the 50-clinic regime (runs where R1 < new R0)."""
    import decrypt_model_mask as DM
    runs = json.load(open(path, encoding="utf-8"))["runs"]
    sett = {}
    for r in runs:
        sett.setdefault((r["dataset"], r["regime"]), []).append(r)
    prim = {k: v for k, v in sett.items() if k[1] in DM.PRIMARY}
    new_r0 = lambda r: max(r["worst_R0_all"], r["cal_worst"])  # noqa: E731
    out = {"runs": len(runs), "primary_runs": int(sum(len(v) for v in prim.values()))}
    out["RC1_diff"], out["RC1_ci95"] = _boot(prim, lambda r: r["cal_worst"] - r["worst_R0_all"], n_boot)
    out["RC1_supported"] = bool(out["RC1_ci95"][0] > 0)
    out["RC2_rho"], out["RC2_ci95"] = _boot(prim, lambda r: (r["worst_all"] - 0.5) / max(new_r0(r) - 0.5, 1e-3),
                                            n_boot)
    lo, hi = out["RC2_ci95"]
    out["RC2_wording"] = ("more than halves" if hi < 0.5 else "reduces by less than half" if lo > 0.5
                          else "about halves")
    out["rho_old"], out["rho_old_ci95"] = _boot(prim, lambda r: (r["worst_all"] - 0.5)
                                                / max(r["worst_R0_all"] - 0.5, 1e-3), n_boot)
    out["R0_old_mean"], _ = _boot(prim, lambda r: r["worst_R0_all"], 200)
    out["R0_new_mean"], _ = _boot(prim, new_r0, 200)
    out["R1_mean"], _ = _boot(prim, lambda r: r["worst_all"], 200)
    out["primary_R1_below_new_R0"] = int(sum(r["worst_all"] < new_r0(r) for v in prim.values() for r in v))
    per = {}
    for rg in sorted({r["regime"] for r in runs}):
        v = [r for r in runs if r["regime"] == rg]
        per[rg] = {"runs": len(v), "R0_old": float(np.mean([r["worst_R0_all"] for r in v])),
                   "R0_cal": float(np.mean([r["cal_worst"] for r in v])),
                   "R0_new": float(np.mean([new_r0(r) for r in v])),
                   "R1": float(np.mean([r["worst_all"] for r in v])),
                   "rho_new": float(np.mean([(r["worst_all"] - 0.5) / max(new_r0(r) - 0.5, 1e-3) for r in v])),
                   "R1_below_new_R0": int(sum(r["worst_all"] < new_r0(r) for r in v)),
                   "R1_below_old_R0": int(sum(r["worst_all"] < r["worst_R0_all"] for r in v)),
                   "per_dataset": {ds: {"R0_old": float(np.mean([r["worst_R0_all"] for r in v if r["dataset"] == ds])),
                                        "R0_new": float(np.mean([new_r0(r) for r in v if r["dataset"] == ds]))}
                                   for ds in sorted({r["dataset"] for r in v})}}
    out["per_regime"] = per
    return out


def stats_w(path, n_boot=5000):
    """Cells averaged over seeds (key d, dataset, class, n, nref), bootstrap over cells as leakage_law.
    WC1  whitened tracing above PM: mean (measured_w - pm), supported if the lower end of the 95 % interval > 0.02.
    WC2  PMW: MAE <= 0.03 with the upper end <= 0.035.
    WC3  PMW safe-side on informative cells (measured_w in 0.55-0.95): share with pmw < measured_w - 0.02 <= 0.25."""
    runs = json.load(open(path, encoding="utf-8"))["runs"]
    acc = {}
    for r in runs:
        for c in r["cells"]:
            key = (r["dataset"], c["d"], c["cls"], c["n"], c["nref"])
            acc.setdefault(key, []).append(c)
    cells = [{k: float(np.mean([c[k] for c in v])) for k in ("measured_w", "measured_plain", "pmw", "pm")}
             for v in acc.values()]
    rng = np.random.default_rng(0)

    def boot(vals):
        vals = np.asarray(vals)
        bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)]
        return float(vals.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]

    mw = np.array([c["measured_w"] for c in cells])
    out = {"cells": len(cells), "runs": len(runs)}
    out["WC1_gap"], out["WC1_ci95"] = boot(mw - np.array([c["pm"] for c in cells]))
    out["WC1_supported"] = bool(out["WC1_ci95"][0] > 0.02)
    err = np.array([c["pmw"] for c in cells]) - mw
    out["WC2_mae"], out["WC2_ci95"] = boot(np.abs(err))
    out["WC2_supported"] = bool(out["WC2_mae"] <= 0.03 and out["WC2_ci95"][1] <= 0.035)
    inf = (mw >= 0.55) & (mw <= 0.95)
    out["WC3_informative"] = int(inf.sum())
    out["WC3_share_under"] = float(np.mean(err[inf] < -0.02)) if inf.any() else None
    out["WC3_supported"] = bool(inf.any() and out["WC3_share_under"] <= 0.25)
    out["pmw_signed"] = float(err.mean())
    out["pmw_max_err"] = float(np.abs(err).max())
    out["pm_mae_vs_plain"] = float(np.mean(np.abs(np.array([c["pm"] for c in cells])
                                                  - np.array([c["measured_plain"] for c in cells]))))
    out["plain_mean"], out["whitened_mean"] = float(np.mean([c["measured_plain"] for c in cells])), float(mw.mean())
    per = {}
    for ds in sorted({k[0] for k in acc}):
        ks = [i for i, k in enumerate(acc) if k[0] == ds]
        per[ds] = {"cells": len(ks), "mae_pmw": float(np.mean(np.abs(err[ks]))),
                   "whitened": float(mw[ks].mean()), "plain": float(np.mean([cells[i]["measured_plain"] for i in ks])),
                   "pm": float(np.mean([cells[i]["pm"] for i in ks]))}
    out["per_dataset"] = per
    ex = {}
    for (ds, d, _c, n, nref), v in acc.items():
        if d == 384 and nref == 500 and n in (50, 300):
            ex.setdefault(f"{ds}|n{n}", []).append([np.mean([x["measured_w"] for x in v]),
                                                    np.mean([x["measured_plain"] for x in v]),
                                                    np.mean([x["pm"] for x in v])])
    out["examples_d384_nref500"] = {k: [float(x) for x in np.mean(v, 0)] for k, v in ex.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["R", "W"], required=True)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--regimes", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--stats", help="summarise this result file and exit")
    ap.add_argument("--stats-out")
    a = ap.parse_args()
    if a.stats:
        res = (stats_r if a.part == "R" else stats_w)(a.stats)
        if a.stats_out:
            with open(a.stats_out, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
        print(json.dumps(res, indent=1))
        return
    if not a.out:
        ap.error("--out is required")
    runs = json.load(open(a.out, encoding="utf-8"))["runs"] if os.path.exists(a.out) else []
    if a.part == "W":
        done = {(r["dataset"], r["seed"]) for r in runs}
        for flag in a.datasets or L.DATASETS:
            for seed in a.seeds or SEEDS_W:
                if (flag, seed) in done:
                    continue
                runs.append(run_w(flag, seed))
                c = runs[-1]["cells"]
                print(flag, seed, len(c), "MAE PMW", round(float(np.mean([abs(x["pmw"] - x["measured_w"]) for x in c])),
                                                         4), flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump({"runs": runs}, fh)
        return
    import decrypt_model_mask as DM
    import decrypt_model_privacy as D
    stored = load_as_runs()
    done = {(r["dataset"], r["regime"], r["seed"]) for r in runs}
    for flag in a.datasets or AS_DATASETS:
        F, y = D.features(flag)
        K = int(y.max()) + 1
        for rg in a.regimes or list(DM.PRIMARY) + ["n150_c50"]:
            for seed in a.seeds or AS_SEEDS:
                key = (flag, rg, seed)
                if key in done or key not in stored:
                    continue
                r = r0_calibrated(F, y, K, rg, seed)
                s = stored[key]
                r.update(dataset=flag, regime=rg, seed=seed, worst_R0_all=s["worst_R0_all"],
                         worst_R0=s["worst_R0"], worst_all=s["worst_all"])
                runs.append(r)
                print(f"{flag} {rg} {seed}: R0 old {s['worst_R0_all']:.3f} cal {r['cal_worst']:.3f} "
                      f"R1 {s['worst_all']:.3f}", flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump({"runs": runs}, fh, indent=1)


if __name__ == "__main__":
    main()
