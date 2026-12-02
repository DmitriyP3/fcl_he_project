"""The statistics of experiments/means_dp_stats.py, computed faster and identically.

The pre-registered script loops over bootstrap resamples in Python (about 11 hours for 20000 resamples of the
confirmation). This script draws the same random numbers in the same order from the same generator and evaluates the
same weighted FAA differences with matrix products (per-segment sums of the Poisson weights of the test images), so
its output equals the pre-registered script's output for the same arguments up to floating-point rounding (checked
by running both with --n-boot 100 on the confirmation).

    python experiments/means_dp_stats_fast.py --runs ... --summary ... --out ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import means_dp_stats as S  # noqa: E402


def seg_matrix(rows, seg, ok, n_img):
    """A[i, s] = sum of ok over the entries of segment s that show test image i, so that the weighted per-segment
    sums of one resample are w @ A, with w the Poisson weights of the test images."""
    A = np.zeros((n_img, int(seg.max()) + 1))
    np.add.at(A, (rows, seg), ok)
    return A


def wfaa_many(w, A_ok, A_all):
    """wfaa for every row of w (B x n_img): weighted accuracy per segment, mean over segments with positive weight."""
    num = w @ A_ok
    den = w @ A_all
    keep = den > 0
    val = np.where(keep, num / np.where(keep, den, 1.0), 0.0)
    return val.sum(1) / keep.sum(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--space", default="c384")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    z = np.load(a.runs)
    runs = defaultdict(dict)
    for key in z.files:
        parts = key.split("|")
        setting, seed = parts[0], int(parts[1])
        ds, reg = setting.split("_", 1)
        if parts[2] in ("seg", "rows"):
            runs[(ds, reg)].setdefault(seed, {})[parts[2]] = z[key]
        elif parts[2] == a.space:
            runs[(ds, reg)].setdefault(seed, {})[parts[3]] = z[key]
    rng = np.random.default_rng(0)
    emat = {}

    def compare(ma, mb, reg):
        keys = sorted(k for k in runs if k[1] == reg)
        recs = {k: [runs[k][s] for s in sorted(runs[k])] for k in keys}
        point = [np.mean([S.wfaa(r[ma], r["seg"], np.ones(len(r["seg"])))
                          - S.wfaa(r[mb], r["seg"], np.ones(len(r["seg"]))) for r in recs[k]]) for k in keys]
        n_img = {k[0]: 1 + max(int(r["rows"].max()) for r in recs[k]) for k in keys}
        # the random numbers, drawn exactly as the pre-registered loop draws them
        wds = {ds_: np.empty((a.n_boot, n_)) for ds_, n_ in n_img.items()}
        picks = {k: np.empty((a.n_boot, len(recs[k])), dtype=np.int64) for k in keys}
        for b in range(a.n_boot):
            w_ds = {ds_: rng.poisson(1.0, n_) for ds_, n_ in sorted(n_img.items())}
            for ds_, w in w_ds.items():
                wds[ds_][b] = w
            for k in keys:
                picks[k][b] = rng.integers(0, len(recs[k]), len(recs[k]))
        boot = np.empty((a.n_boot, len(keys)))
        for j, k in enumerate(keys):
            # difference of every seed's record under every resample's weights, then the mean over the picked seeds
            diffs = np.empty((a.n_boot, len(recs[k])))
            n_ = wds[k[0]].shape[1]
            for q, r in enumerate(recs[k]):
                for nm_ in ("__all__", ma, mb):
                    key_ = (id(r["seg"]), nm_)
                    if key_ not in emat:
                        emat[key_] = seg_matrix(r["rows"], r["seg"], np.ones(len(r["seg"])) if nm_ == "__all__"
                                                else r[nm_].astype(float), n_)
                A_all = emat[(id(r["seg"]), "__all__")]
                diffs[:, q] = (wfaa_many(wds[k[0]], emat[(id(r["seg"]), ma)], A_all)
                               - wfaa_many(wds[k[0]], emat[(id(r["seg"]), mb)], A_all))
            boot[:, j] = np.take_along_axis(diffs, picks[k], axis=1).mean(1)
        pooled = boot.mean(1)
        return {"diff_pp": 100 * float(np.mean(point)),
                "ci95_pp": [100 * float(np.percentile(pooled, 2.5)), 100 * float(np.percentile(pooled, 97.5))],
                "p": float(min(1.0, 2 * min((pooled <= 0).mean(), (pooled >= 0).mean()))),
                "settings_won": int(sum(x > 0 for x in point)), "settings": len(keys),
                "per_setting": {f"{k[0]}_{k[1]}": 100 * float(x) for k, x in zip(keys, point)}}

    # from here on the pre-registered script, line for line, with compare() above
    out = {"primary": {}, "secondary": {}, "protection": {}}
    for name, (ma, mb, reg) in S.PRIMARY.items():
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
    P = S.PROTECT
    for reg, eps, crit in P["cells"]:
        att = [v[a.space]["attack"][eps] for k, v in summ["per_setting"].items()
               if k.split("_", 1)[1] == reg and eps in v.get(a.space, {}).get("attack", {})]
        if not att:
            continue
        runs_auc = np.array([v for x in att for v in x["auc_runs"]])
        runs_tpr = np.array([v for x in att for v in x["tpr1_runs"]])
        bs = np.array([runs_auc[rng.integers(0, len(runs_auc), len(runs_auc))].mean() for _ in range(a.n_boot)])
        hi = float(np.percentile(bs, 97.5))
        share = sum(x["runs_p_below_005"] for x in att) / max(1, sum(x["runs"] for x in att))
        out["protection"][f"{reg}, eps {eps}"] = {"eps": eps, "criterion": crit,
                                                  "auc_mean": float(runs_auc.mean()), "auc_ci95_hi": hi,
                                                  "tpr1_mean": float(runs_tpr.mean()), "share_p_below_005": share,
                                                  "runs": int(len(runs_auc)),
                                                  "met": bool(hi <= P["auc_ci_hi_max"]
                                                              and runs_tpr.mean() <= P["tpr1_max"])}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["primary"].items():
        print(f"{k}: {v['diff_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}; {v['ci95_pp'][1]:+.2f}] Holm p {v['p_holm']:.4f} "
              f"({v['settings_won']}/{v['settings']})")
    for k, v in out["protection"].items():
        print(f"protection {k}: AUC {v['auc_mean']:.3f} (CI hi {v['auc_ci95_hi']:.3f}) TPR@1% {v['tpr1_mean']:.3f} "
              f"share p<0.05 {v['share_p_below_005']:.2f} -> {'met' if v['met'] else 'NOT met'}")


if __name__ == "__main__":
    main()
