"""Two robustness checks of the accuracy comparisons, read from existing result files (post hoc).

1. Equal labelled data: E1-E4 on seeds 124-130 alone (equal_data_s7_{F,S}_stats.json, written by
   experiments/equal_data_stats.py --seeds 124-130), Holm over the eight comparisons.
2. New classes: LDA against the baselines with the dataset as the unit (mean over the clinic sizes of a dataset),
   Wilcoxon signed-rank test, because settings of one dataset are not independent."""
import json
import time

import numpy as np
from scipy.stats import wilcoxon

DP = "results/deep_prompts/"
rows = []
for g in ("F", "S"):
    d = json.load(open(f"{DP}equal_data_s7_{g}_stats.json", encoding="utf-8"))["groups"][g]["primary"]
    for name, v in d.items():
        p = v["pooled"]
        rows.append({"group": g, "hypothesis": name.split()[0], "diff_pp": p["diff_pp"], "ci95_pp": p["ci95_pp"],
                     "p": p["p"]})
run = 0.0
for k, i in enumerate(sorted(range(len(rows)), key=lambda i: rows[i]["p"])):
    run = max(run, min(1.0, (len(rows) - k) * rows[i]["p"]))
    rows[i].update(p_holm8=round(run, 6), supported=bool(run < 0.05 and rows[i]["diff_pp"] > 0))

L = json.load(open("results/analytic/analytic_results.json", encoding="utf-8"))["L"]
by_dataset = {}
for subset, keep in (("nine", lambda n: True), ("seven", lambda n: not n.endswith("_ext"))):
    by_dataset[subset] = {}
    for a in ("proto_fed", "ridge_fed", "aligned_fed", "lda_local"):
        per = {}
        for r in L:
            if keep(r["dataset"]):
                per.setdefault(r["dataset"], []).append(float(np.mean(r[f"lda_fed_minus_{a}"])))
        v = np.array([np.mean(x) for x in per.values()])
        by_dataset[subset][a] = {"datasets": len(v), "ahead": int((v > 0).sum()), "mean_pp": 100 * float(v.mean()),
                                 "p": float(wilcoxon(v).pvalue)}
out = {"status": "post hoc", "written": time.strftime("%Y-%m-%dT%H:%M:%S"), "equal_data_seeds_124_130": rows,
       "new_classes_by_dataset": by_dataset}
json.dump(out, open(DP + "robustness_checks.json", "w", encoding="utf-8"), indent=1)
for r in rows:
    print(r)
print(json.dumps(by_dataset, indent=1))
