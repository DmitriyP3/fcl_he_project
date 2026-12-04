#!/usr/bin/env python3
"""Review 12: descriptive numbers recomputed from the stored results (no new runs), so that the paper takes them from
a file instead of from the reviewer's text.

  leakage_bands   MAE of P2 (Gram, leverage attack) and PM (class means, tracing) by band of the measured AUC:
                  near chance (< 0.55), informative (0.55-0.95), saturated (> 0.95), with the signed error
                  (prediction - measured; negative = under-prediction) and a bootstrap interval over cells
                  stratified by dataset (as in leakage_law.py).
  lira_runs       offline LiRA (decrypt_model_lira.json): in how many runs each added attack beats the
                  pre-specified ones, and per regime the runs in which the strongest attack on the released
                  classifiers is below the strongest on the sums, with the per-run ratio of excess AUC.
  new_classes_27  Table 2 with all 27 settings of run_analytic.py part L (including the two cohorts rebuilt from
                  raw images, CRC-VAL-HE-7K and COVID-19 Radiography, which are not independent of MedMNIST and are
                  left out of the paper's 21): LDA minus each other classifier, wins and Wilcoxon p.
  dp_cells        DP class sums against the clinic alone in every cell of the confirmation (secondary comparisons
                  of confirm_means_dp_stats.json), with the per-dataset spread.

    python experiments/review12_numbers.py --out results/deep_prompts/review12_numbers.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(*p):
    with open(os.path.join(RES, *p), encoding="utf-8") as fh:
        return json.load(fh)


def wilcoxon(x):
    from scipy import stats
    x = np.asarray(x, dtype=float)
    x = x[np.abs(x) > 1e-12]
    return float(stats.wilcoxon(x).pvalue) if len(x) >= 5 else float("nan")


def band_stats(cells, n_boot=5000, seed=0):
    """cells: {(dataset, ...): (measured, predicted)} seed-averaged."""
    bands = {"near_chance_lt_0.55": lambda m: m < 0.55, "informative_0.55_0.95": lambda m: 0.55 <= m <= 0.95,
             "saturated_gt_0.95": lambda m: m > 0.95, "above_0.99": lambda m: m > 0.99, "all": lambda m: True}
    out = {}
    rng = np.random.default_rng(seed)
    for name, f in bands.items():
        ks = [k for k, (m, _) in cells.items() if f(m)]
        if not ks:
            continue
        err = np.array([cells[k][1] - cells[k][0] for k in ks])
        by = {}
        for k, e in zip(ks, err):
            by.setdefault(k[0], []).append(abs(e))
        boots = [np.mean(np.concatenate([rng.choice(v, len(v)) for v in by.values()])) for _ in range(n_boot)]
        hi = [cells[k] for k in ks]
        out[name] = {"cells": len(ks), "share": len(ks) / len(cells), "mae": float(np.abs(err).mean()),
                     "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "signed_pred_minus_meas": float(err.mean()), "max_abs": float(np.abs(err).max()),
                     "share_under_by_more_than_0.02": float(np.mean(err < -0.02)),
                     "mean_measured": float(np.mean([m for m, _ in hi]))}
    return out


def leakage_bands():
    import leakage_law as L
    runs = load("deep_prompts", "leakage_law.json")["runs"]
    res = {}
    for part, pred in (("gram", "p2"), ("means", "pm")):
        c = L._cells(runs, part, pred)
        cells = {k: (float(np.mean([m for _, m, _ in v])), float(np.mean([p for _, _, p in v]))) for k, v in c.items()}
        res[f"{part}_{pred}"] = band_stats(cells)
        # PM above 0.7 measured: the under-prediction the reviewer saw
        if part == "means":
            hi = {k: v for k, v in cells.items() if v[0] > 0.7}
            if hi:
                e = np.array([p - m for m, p in hi.values()])
                res["means_pm"]["measured_gt_0.7"] = {"cells": len(hi), "signed_pred_minus_meas": float(e.mean()),
                                                     "share_under": float(np.mean(e < 0))}
    return res


def lira_runs():
    d = load("deep_prompts", "decrypt_model_lira.json")["runs"]
    added = ("lira", "lira_pub", "lira_pub_logit", "combo_calib", "drop_calib")
    lira_only = ("lira", "lira_pub", "lira_pub_logit")
    out = {"runs": len(d),
           "any_added_beats_prespecified": int(sum(max(r[a] for a in added if a in r) > r["worst_R1"] for r in d)),
           "lira_alone_beats_prespecified": int(sum(max(r[a] for a in lira_only if a in r) > r["worst_R1"]
                                                    for r in d))}
    per = {}
    for r in d:
        rho = (r["worst_R1_strong"] - 0.5) / max(1e-12, r["worst_R0_strong"] - 0.5)
        rho0 = (r["worst_R1_strong"] - 0.5) / max(1e-12, r["worst_R0"] - 0.5)
        per.setdefault(r["regime"], []).append((r["worst_R1_strong"] < r["worst_R0_strong"], rho, r["dataset"],
                                                r["seed"], rho0, r["worst_R1_strong"] - r["worst_R0"]))
    out["per_regime"] = {}
    for rg, v in per.items():
        rhos = np.array([x[1] for x in v])
        imax = int(np.argmax(rhos))
        out["per_regime"][rg] = {"runs": len(v), "lower_than_sums": int(sum(x[0] for x in v)),
                                 "rho_mean": float(rhos.mean()), "rho_max": float(rhos.max()),
                                 "rho_max_run": f"{v[imax][2]} seed {v[imax][3]}",
                                 "rho_above_1": int((rhos > 1).sum()),
                                 # against the pre-specified attacks on the sums only (worst_R0_strong also takes
                                 # the attacks on the classifiers, which the sums contain)
                                 "above_prespecified_sum_attacks": int(sum(x[5] > 0 for x in v)),
                                 "max_excess_auc_over_prespecified": float(max(x[5] for x in v)),
                                 "rho_vs_prespecified_max": float(max(x[4] for x in v))}
    return out


def new_classes_27():
    d = load("analytic", "analytic_results.json")
    out = {}
    for subset, keep in (("all_27", lambda r: True), ("paper_21", lambda r: not r["dataset"].endswith("_ext"))):
        rows = [r for r in d["L"] if keep(r)]
        res = {"settings": len(rows)}
        for a in ("proto_fed", "ridge_fed", "aligned_fed", "head_fed", "lda_local"):
            v = np.array([np.mean(r[f"lda_fed_minus_{a}"]) for r in rows if f"lda_fed_minus_{a}" in r]) \
                if a != "head_fed" else np.array([r["lda_fed"] - r["head_fed"] for r in rows])
            res[a] = {"wins": int((v > 0).sum()), "mean_pp": float(100 * v.mean()), "p": wilcoxon(v)}
        R = [r for r in d.get("R", []) if keep(r)]
        if R:
            m = [float(np.mean(r["lda_fed_minus_aligned_best"])) for r in R]
            res["aligned_best"] = {"wins": int(sum(x > 0 for x in m)), "mean_pp": 100 * float(np.mean(m)),
                                   "p": wilcoxon(m)}
        out[subset] = res
    out["ext_cohorts"] = sorted({r["dataset"] for r in d["L"] if r["dataset"].endswith("_ext")})
    return out


def dp_cells():
    s = load("deep_prompts", "confirm_means_dp_stats.json")["secondary"]
    out = {}
    for k, v in s.items():
        if " vs alone" in k:
            out[k] = {"diff_pp": v["diff_pp"], "ci95_pp": v["ci95_pp"], "settings_won": v["settings_won"],
                      "settings": v["settings"], "per_setting": v["per_setting"]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"leakage_bands": leakage_bands(), "lira_runs": lira_runs(), "new_classes": new_classes_27(),
           "dp_cells": dp_cells()}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
