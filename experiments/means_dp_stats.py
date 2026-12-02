"""Statistics of the shared-means DP confirmation (experiments/confirm_means_dp.py): paired FAA differences with a
bootstrap over seeds and test images (one Poisson weight per test image of a dataset, shared by the methods and the
federations of that dataset), Holm over the primary hypotheses, and the pre-registered protection criteria.

    python experiments/means_dp_stats.py --runs results/deep_prompts/confirm_means_dp_runs.npz \\
        --summary results/deep_prompts/confirm_means_dp.json --out results/deep_prompts/confirm_means_dp_stats.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

PRIMARY = {"P1 shared means under DP (eps 1) vs alone, fifty clinics of 150": ("dp1_iv", "alone", "n150_noniid_c50"),
           "P2 shared means under DP (eps 2) vs alone, thirty clinics of 150": ("dp2_iv", "alone", "n150_noniid_c30")}
# protection criterion (pre-registered): at eps 1, upper end of the 95 % bootstrap interval (over runs) of the mean AUC
# of the primary tracing attack at most 0.53 and mean TPR at 1 % FPR at most 2 %; the other cells are descriptive
PROTECT = {"cells": (("n150_noniid_c50", "1", True), ("n150_noniid_c30", "1", True), ("n150_noniid_c30", "2", False),
                     ("n150_noniid_c50", "2", False)),
           "auc_ci_hi_max": 0.53, "tpr1_max": 0.02}


def wfaa(ok, seg, w):
    num = np.bincount(seg, weights=ok * w)
    den = np.bincount(seg, weights=w)
    keep = den > 0
    return float(np.mean(num[keep] / den[keep]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--space", default="c384")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.runs)
    runs = defaultdict(dict)                  # (dataset, regime) -> seed -> {variant: ok, seg, rows}
    for key in z.files:
        parts = key.split("|")
        setting, seed = parts[0], int(parts[1])
        ds, reg = setting.split("_", 1)
        if parts[2] in ("seg", "rows"):
            runs[(ds, reg)].setdefault(seed, {})[parts[2]] = z[key]
        elif parts[2] == a.space:
            runs[(ds, reg)].setdefault(seed, {})[parts[3]] = z[key]
    rng = np.random.default_rng(0)

    def compare(ma, mb, reg):
        keys = sorted(k for k in runs if k[1] == reg)
        recs = {k: [runs[k][s] for s in sorted(runs[k])] for k in keys}
        point = [np.mean([wfaa(r[ma], r["seg"], np.ones(len(r["seg"]))) - wfaa(r[mb], r["seg"], np.ones(len(r["seg"])))
                          for r in recs[k]]) for k in keys]
        n_img = {k[0]: 1 + max(int(r["rows"].max()) for r in recs[k]) for k in keys}
        boot = np.empty((a.n_boot, len(keys)))
        for b in range(a.n_boot):
            w_ds = {ds_: rng.poisson(1.0, n_) for ds_, n_ in sorted(n_img.items())}
            for j, k in enumerate(keys):
                rs = recs[k]
                pick = rng.integers(0, len(rs), len(rs))
                boot[b, j] = np.mean([wfaa(rs[q][ma], rs[q]["seg"], w_ds[k[0]][rs[q]["rows"]])
                                      - wfaa(rs[q][mb], rs[q]["seg"], w_ds[k[0]][rs[q]["rows"]]) for q in pick])
        pooled = boot.mean(1)
        return {"diff_pp": 100 * float(np.mean(point)),
                "ci95_pp": [100 * float(np.percentile(pooled, 2.5)), 100 * float(np.percentile(pooled, 97.5))],
                "p": float(min(1.0, 2 * min((pooled <= 0).mean(), (pooled >= 0).mean()))),
                "settings_won": int(sum(x > 0 for x in point)), "settings": len(keys),
                "per_setting": {f"{k[0]}_{k[1]}": 100 * float(x) for k, x in zip(keys, point)}}
    out = {"primary": {}, "secondary": {}, "protection": {}}
    for name, (ma, mb, reg) in PRIMARY.items():
        if any(k[1] == reg for k in runs):
            out["primary"][name] = compare(ma, mb, reg)
    ps = sorted(out["primary"], key=lambda k: out["primary"][k]["p"])
    for i, k in enumerate(ps):
        out["primary"][k]["p_holm"] = float(min(1.0, max(out["primary"][kk]["p"] * (len(ps) - j)
                                                         for j, kk in enumerate(ps[:i + 1]))))
    regs = sorted({k[1] for k in runs})
    variants = sorted({v for k in runs for s in runs[k] for v in runs[k][s] if v not in ("seg", "rows")})
    for reg in regs:
        for v in variants:
            if v != "alone":
                out["secondary"][f"{v} vs alone, {reg}"] = compare(v, "alone", reg)
        if "means" in variants and "full" in variants:
            out["secondary"][f"means vs full, {reg}"] = compare("means", "full", reg)
        for v in variants:
            if v.endswith("_iv"):
                out["secondary"][f"{v} vs means (no DP), {reg}"] = compare(v, "means", reg)
    summ = json.load(open(a.summary, encoding="utf-8"))
    for reg, eps, crit in PROTECT["cells"]:
        att = [v[a.space]["attack"][eps] for k, v in summ["per_setting"].items()
               if k.split("_", 1)[1] == reg and eps in v.get(a.space, {}).get("attack", {})]
        if not att:
            continue
        # per run: AUC and TPR at 1 % FPR of the primary attack; bootstrap over runs for the AUC interval
        runs_auc = np.array([v for x in att for v in x["auc_runs"]])
        runs_tpr = np.array([v for x in att for v in x["tpr1_runs"]])
        bs = np.array([runs_auc[rng.integers(0, len(runs_auc), len(runs_auc))].mean() for _ in range(a.n_boot)])
        hi = float(np.percentile(bs, 97.5))
        share = sum(x["runs_p_below_005"] for x in att) / max(1, sum(x["runs"] for x in att))
        out["protection"][f"{reg}, eps {eps}"] = {"eps": eps, "criterion": crit,
                                                  "auc_mean": float(runs_auc.mean()), "auc_ci95_hi": hi,
                                  "tpr1_mean": float(runs_tpr.mean()), "share_p_below_005": share,
                                  "runs": int(len(runs_auc)),
                                  "met": bool(hi <= PROTECT["auc_ci_hi_max"]
                                              and runs_tpr.mean() <= PROTECT["tpr1_max"])}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["primary"].items():
        print(f"{k}: {v['diff_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}; {v['ci95_pp'][1]:+.2f}] Holm p {v['p_holm']:.4f} "
              f"({v['settings_won']}/{v['settings']})")
    for k, v in out["protection"].items():
        print(f"protection {k}: AUC {v['auc_mean']:.3f} (CI hi {v['auc_ci95_hi']:.3f}) TPR@1% {v['tpr1_mean']:.3f} "
              f"share p<0.05 "
              f"{v['share_p_below_005']:.2f} -> {'met' if v['met'] else 'NOT met'}")


if __name__ == "__main__":
    main()
