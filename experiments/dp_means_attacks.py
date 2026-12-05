#!/usr/bin/env python3
"""Attack suite, part B (after review 12): stronger tests on the shared class means under DP.

experiments/confirm_means_dp.py releases, per task and clinic, the class sums C and counts n with Gaussian noise of
known standard deviation (the summed release of the other clinics carries sigma_C per entry of every class sum).
Its attack is the tracing test whitened with the attacker's own within-class covariance (or not whitened). Against
a release with KNOWN noise, the Neyman-Pearson test for one candidate x of class k (the others' last-task class mean
mu_L moves by (x - m_k) / N_L if x is a member) whitens with the covariance of mu_L - m_ref under no membership:
    Cov_k = Sigma (1 / N_L,k + 1 / N_R,k) + (sigma_C^2 / N_L,k^2 + (T - 1) sigma_C^2 / N_R,k^2) I
(Sigma the within-class covariance, estimated from the attacker's own images; m_ref the others' earlier-task means,
noise (T - 1) sigma_C^2 / N_R^2 per entry). Statistic: z = (x - m)^T Cov^-1 (mu_L - m) / sqrt((x - m)^T Cov^-1 (x - m)).
Variants:
  np01, np05       Sigma = own within-class covariance with shrinkage 0.1 / 0.5, m = m_ref
  np01_own         m = the inverse-variance mean of m_ref and the attacker's own class mean (noise-free), so the
                   reference is less noisy; mu_L - m uses the same m
  np01_t           np01 with the earlier tasks' means and the last-task means each centred by the class-pooled
                   mean shift (removes a common drift between tasks)
  llr_pub          the log-likelihood ratio of a red-team pass: x~ = x - m_k, r = S - n m_k (S the others' noisy
                   last-task class sum, n its noisy count, m_k the class mean of public images passed through the
                   same centring), Gamma = n Sigma_k + sigma_C^2 I + sigma_n^2 m_k m_k^T + n^2 Sigma_k / n_pub,k,
                   score x~^T Gamma^-1 r - x~^T Gamma^-1 x~ / 2 (ranked as is, not as a z score); Sigma_k the public
                   class covariance shrunk by 0.1 towards the pooled one
  llr_pub_z        the same first term divided by sqrt(x~^T Gamma^-1 x~)
  llr_pubown       llr_pub with m_k and Sigma_k from the public images plus the attacker's own images
Public images: training images of the split that no clinic holds and that are not candidates.
The confirmation is rerun unchanged (same generators, so the same releases; the scores of the pre-specified attack
are checked against confirm_means_dp.json for the confirmation seeds) and the inputs of its attack are captured.

    python experiments/dp_means_attacks.py --seeds 101 ... --out results/deep_prompts/dp_means_attacks.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NEW = ("np01", "np05", "np01_own", "np01_t", "llr_pub", "llr_pub_z", "llr_pubown")


def llr_scores(Fc, yc, S_sum, n_hat, Pm, Pc, Pn, sig_c, sig_n):
    """Log-likelihood ratio (llr) and its z form per candidate. Pm d x K public class means, Pc list of class
    covariances, Pn class counts of the reference images."""
    d = Fc.shape[1]
    llr, zs = np.empty(len(yc)), np.empty(len(yc))
    for k in np.unique(yc):
        nk = max(float(n_hat[k]), 1.0)
        m = Pm[:, k]
        Gam = nk * Pc[k] + sig_c ** 2 * np.eye(d) + sig_n ** 2 * np.outer(m, m) + nk ** 2 * Pc[k] / max(Pn[k], 1)
        P = np.linalg.inv(Gam)
        rows = yc == k
        A = Fc[rows] - m[None]
        rr = S_sum[:, k] - nk * m
        t1 = A @ (P @ rr)
        q = np.einsum("ij,jk,ik->i", A, P, A)
        llr[rows] = t1 - 0.5 * q
        zs[rows] = t1 / np.sqrt(np.maximum(q, 1e-24))
    return llr, zs


def class_stats(X, yX, K, shrink=0.1):
    d = X.shape[1]
    Pm, Pn, covs = np.zeros((d, K)), np.zeros(K), []
    for k in range(K):
        Xk = X[yX == k]
        Pn[k] = len(Xk)
        Pm[:, k] = Xk.mean(0) if len(Xk) else 0.0
    R = X - Pm[:, yX].T
    pooled = R.T @ R / max(1, len(X) - K)
    for k in range(K):
        Xk = X[yX == k] - Pm[:, k][None]
        ck = Xk.T @ Xk / max(1, len(Xk) - 1) if len(Xk) > 1 else pooled
        covs.append((1 - shrink) * ck + shrink * pooled)
    return Pm, covs, Pn


def np_scores(Fc, yc, mu_L, N_L, m_R, N_R, Sig, sig_c, T, own_mean=None, own_n=None, drift=False):
    """The known-noise Neyman-Pearson tracing statistic per candidate (rows of Fc, classes yc)."""
    d, K = mu_L.shape
    NL, NR = np.maximum(N_L, 1.0), np.maximum(N_R, 1.0)
    m = m_R.copy()
    vR = (T - 1) * sig_c ** 2 / NR ** 2                      # noise variance per entry of m_R
    if own_mean is not None:
        # inverse-variance combination per class: isotropic proxy of the variances (trace / d)
        s_tr = np.trace(Sig) / d
        v_own = s_tr / np.maximum(own_n, 1.0)
        v_R = s_tr / NR + vR
        w = np.where(own_n > 0, v_R / (v_R + v_own), 0.0)
        m = (1 - w)[None, :] * m_R + w[None, :] * own_mean
        vR = (1 - w) ** 2 * vR                                # the noise share left in m (sampling part in Sigma)
    Dl = mu_L - m
    if drift:
        Dl = Dl - (Dl * NL[None]).sum(1, keepdims=True) / NL.sum()
    out = np.empty(len(yc))
    for k in np.unique(yc):
        Ck = Sig * (1.0 / NL[k] + 1.0 / NR[k]) + (sig_c ** 2 / NL[k] ** 2 + vR[k]) * np.eye(d)
        P = np.linalg.inv(Ck)
        rows = yc == k
        A = Fc[rows] - m[:, k][None]
        num = A @ (P @ Dl[:, k])
        den = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", A, P, A), 1e-24))
        out[rows] = num / den
    return out


def stats(paths, n_boot=20000):
    """Pooled over datasets per regime and budget (the protocol's cells): per attack variant the mean AUC over runs,
    the upper end of its 95 % bootstrap interval over runs, mean TPR at 1 % FPR and the criterion of the shared-means
    confirmation (upper end <= 0.53 and TPR <= 2 %); BS: the criterion holds for EVERY variant (old and new)."""
    runs = []
    for p_ in paths:
        runs += json.load(open(p_, encoding="utf-8"))["runs"]
    rng = np.random.default_rng(0)
    out = {"runs": len(runs), "cells": {}}
    for reg in sorted({r["cell"].split("_", 1)[1] for r in runs}):
        for eps in sorted({r["eps"] for r in runs if r["eps"] is not None}):
            rs = [r for r in runs if r["cell"].split("_", 1)[1] == reg and r["eps"] == eps]
            cell = {}
            for nm in rs[0]["auc"]:
                v = np.array([r["auc"][nm] for r in rs])
                bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
                t1 = float(np.mean([r["tpr1"][nm] for r in rs]))
                cell[nm] = {"auc_mean": float(v.mean()), "auc_ci95": [float(np.percentile(bs, 2.5)),
                                                                     float(np.percentile(bs, 97.5))],
                            "tpr1_mean": t1, "criterion_met": bool(np.percentile(bs, 97.5) <= 0.53 and t1 <= 0.02),
                            "per_dataset": {ds: float(np.mean([r["auc"][nm] for r in rs
                                                               if r["cell"].split("_", 1)[0] == ds]))
                                            for ds in sorted({r["cell"].split("_", 1)[0] for r in rs})}}
            s_c = rs[0]["sigma_c"]
            worst = max(cell, key=lambda k: cell[k]["auc_mean"])
            out["cells"][f"{reg}|eps{eps:g}"] = {
                "variants": cell, "runs": len(rs), "criterion_met_all_variants": bool(all(c["criterion_met"]
                                                                                         for c in cell.values())),
                "criterion_met_prespecified": cell["w0.5"]["criterion_met"], "strongest": worst,
                "oracle_auc_bound": 0.5 * (1.0 + math.erf(1.0 / (math.sqrt(2.0) * s_c) / math.sqrt(2.0)))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--stats", nargs="+")
    ap.add_argument("--stats-out")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 111)))
    ap.add_argument("--test", default="fresh6", choices=["fresh6", "check"])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--regimes", nargs="+", default=["n150_noniid_c30", "n150_noniid_c50"])
    ap.add_argument("--eps", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--n-boot", type=int, default=20000)
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        if a.stats_out:
            with open(a.stats_out, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
        for k, v in res["cells"].items():
            print(k, "all variants met:", v["criterion_met_all_variants"], "pre-specified met:",
                  v["criterion_met_prespecified"], "strongest", v["strongest"],
                  {n: (round(x["auc_mean"], 4), round(x["auc_ci95"][1], 4), round(x["tpr1_mean"], 3))
                   for n, x in v["variants"].items()}, "bound", round(v["oracle_auc_bound"], 3))
        return
    if not a.out:
        ap.error("--out is required")
    import confirm_means_dp as CD
    import hybrid_privacy as HP
    import means_privacy as MP
    from prompt_privacy import tpr_at

    from core.dp_accountant import noise_for_epsilon
    captured, last_cov, ctx = [], [None], {}
    wc0, tr0 = MP.within_cov, MP.tracing_scores
    import deep_prompts as DPR
    ls0, ev0, ce0 = DPR.load_split, CD.eval_space, CD.centre

    def rec_ls(*args, **kw):
        out = ls0(*args, **kw)
        ctx["ytr"] = np.asarray(out[1])
        return out

    def rec_ev(Q, task_rows, own_rows, tests, vr, yv, Fc_idx, *args, **kw):
        ctx["task_rows"], ctx["own_rows"], ctx["Fc_idx"] = task_rows, own_rows, Fc_idx
        return ev0(Q, task_rows, own_rows, tests, vr, yv, Fc_idx, *args, **kw)

    def rec_ce(Q, m):
        out = ce0(Q, m)
        ctx["Qtr"] = out[0]
        return out
    DPR.load_split, CD.eval_space, CD.centre = rec_ls, rec_ev, rec_ce

    def rec_wc(G, C, N, shrink):
        last_cov[0] = (G, C, N)
        return wc0(G, C, N, shrink)

    def rec_tr(Fc, yc, mu_last, n_last, m_ref, n_ref, S=None):
        rec = dict(Fc=np.array(Fc), yc=np.array(yc), mu_L=np.array(mu_last), N_L=np.array(n_last),
                   m_R=np.array(m_ref), N_R=np.array(n_ref), own=last_cov[0], S=S)
        if S is None:            # the last of the three calls of one budget: public and own images, centred
            used = np.concatenate([r_ for r_, _ in ctx["own_rows"]] + [np.asarray(ctx["Fc_idx"][0]),
                                                                        np.asarray(ctx["Fc_idx"][1])])
            pub = np.setdiff1d(np.arange(len(ctx["ytr"])), used)
            own_r, own_y = ctx["own_rows"][-1]
            rec["pub"] = (ctx["Qtr"][pub], ctx["ytr"][pub], ctx["Qtr"][own_r], own_y)
        captured.append(rec)
        return tr0(Fc, yc, mu_last, n_last, m_ref, n_ref, S)

    MP.within_cov, MP.tracing_scores = rec_wc, rec_tr
    tmp = a.out + ".rerun.json"
    argv = ["confirm_means_dp.py", "--test", a.test, "--regimes", *a.regimes, "--spaces", "c384", "--eps",
            *map(str, a.eps), "--n-perm", "10", "--seeds", *map(str, a.seeds), "--out", tmp]
    if a.datasets:
        argv += ["--datasets", *a.datasets]
    sys.argv = argv
    CD.main()
    rerun = json.load(open(tmp, encoding="utf-8"))
    keys = list(rerun["per_setting"])
    budgets = [None] + list(a.eps)
    per = 3 * len(budgets)                         # tracing w0.5, w0.1, plain per budget
    assert len(captured) == per * len(a.seeds) * len(keys), (len(captured), keys)
    T = 3
    out = {"note": __doc__.split("\n\n")[0], "test": a.test, "seeds": a.seeds, "cells": {}, "runs": []}
    for ki, key in enumerate(keys):
        for si, seed in enumerate(a.seeds):
            for bi, eps in enumerate(budgets):
                base = (ki * len(a.seeds) + si) * per + 3 * bi
                c05, c01, cpl = captured[base: base + 3]
                assert c05["S"] is not None and cpl["S"] is None
                lab = np.r_[np.ones(int((len(c05["yc"]) + 0) // 2)), np.zeros(len(c05["yc"]) // 2)].astype(int)
                if eps is None:
                    sig_c = 0.0
                else:
                    sig_c = CD.budget(noise_for_epsilon(1.0, 1, CD.DELTA, eps), "c384")[0]
                Xp, yp, Xo, yo = cpl["pub"]
                # amendment 3: the attacker's own images may hold a class absent from the public images and the
                # candidates; count it (identical K, hence identical scores, in every run that did not fail)
                Pm, Pc, Pn = class_stats(Xp, yp, int(max(yp.max(), c05["yc"].max(), yo.max())) + 1)
                Pm2, Pc2, Pn2 = class_stats(np.concatenate([Xp, Xo]), np.concatenate([yp, yo]), Pm.shape[1])
                sig_n = 0.0 if eps is None else CD.budget(noise_for_epsilon(1.0, 1, CD.DELTA, eps), "c384")[1]
                Ga, Ca, Na = c05["own"]
                own_mean = Ca / np.maximum(Na, 1.0)[None]
                args = (c05["Fc"], c05["yc"], c05["mu_L"], c05["N_L"], c05["m_R"], c05["N_R"])
                S01, S05 = c01["S"], c05["S"]
                sc = {"w0.5": tr0(*args, S05), "w0.1": tr0(*args, S01), "plain": tr0(*args, None),
                      "np01": np_scores(*args, S01, sig_c, T), "np05": np_scores(*args, S05, sig_c, T),
                      "np01_own": np_scores(*args, S01, sig_c, T, own_mean, Na),
                      "np01_t": np_scores(*args, S01, sig_c, T, drift=True)}
                S_sum = c05["mu_L"] * np.maximum(c05["N_L"], 1.0)[None]
                sc["llr_pub"], sc["llr_pub_z"] = llr_scores(c05["Fc"], c05["yc"], S_sum, c05["N_L"], Pm, Pc, Pn,
                                                            sig_c, sig_n)
                sc["llr_pubown"], _ = llr_scores(c05["Fc"], c05["yc"], S_sum, c05["N_L"], Pm2, Pc2, Pn2, sig_c,
                                                 sig_n)
                aucs = {k: float(HP.auc_fast(v, lab)) for k, v in sc.items()}
                tprs = {k: float(tpr_at(v, lab)) for k, v in sc.items()}
                if eps is not None and a.test == "fresh6":
                    # amendment 1: the path was relative to the output folder and failed for a subfolder
                    conf = json.load(open(os.path.join(ROOT, "results", "deep_prompts", "confirm_means_dp.json"),
                                          encoding="utf-8"))
                    ref = conf["per_setting"].get(key, {}).get("c384", {}).get("attack", {}).get(f"{eps:g}")
                    if ref is not None and seed in range(101, 111):
                        assert abs(ref["auc_runs"][seed - 101] - aucs["w0.5"]) < 1e-9, (key, seed, eps)
                out["runs"].append({"cell": key, "seed": seed, "eps": eps, "sigma_c": sig_c, "auc": aucs,
                                    "tpr1": tprs, "members": int(lab.sum())})
                print(key, seed, eps, {k: round(v, 3) for k, v in aucs.items()}, flush=True)
    rng = np.random.default_rng(0)
    for key in keys:
        for eps in a.eps:
            rs = [r for r in out["runs"] if r["cell"] == key and r["eps"] == eps]
            cell = {}
            for nm in rs[0]["auc"]:
                v = np.array([r["auc"][nm] for r in rs])
                bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(a.n_boot)])
                t1 = float(np.mean([r["tpr1"][nm] for r in rs]))
                cell[nm] = {"auc_mean": float(v.mean()), "auc_ci95_hi": float(np.percentile(bs, 97.5)),
                            "tpr1_mean": t1, "criterion_met": bool(np.percentile(bs, 97.5) <= 0.53 and t1 <= 0.02),
                            "runs": int(len(v))}
            s_c = rs[0]["sigma_c"]
            cell["oracle_auc_bound"] = 0.5 * (1.0 + math.erf(1.0 / (math.sqrt(2.0) * s_c) / math.sqrt(2.0)))
            out["cells"][f"{key}|eps{eps:g}"] = cell
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["cells"].items():
        print(k, {n: (round(x["auc_mean"], 4), round(x["auc_ci95_hi"], 4), x["criterion_met"])
                  for n, x in v.items() if isinstance(x, dict)}, "bound", round(v["oracle_auc_bound"], 3))


if __name__ == "__main__":
    main()
