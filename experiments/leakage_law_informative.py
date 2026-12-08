"""Post hoc (review 08.12): the predictor errors of leakage_law.json on informative cells only.

A cell is a dataset x configuration of the Gram part (leverage attack) or the means part (tracing attack), its
measured AUC and prediction averaged over seeds, exactly as experiments/leakage_law.py does for L1-L3. Cells with a
seed-averaged measured AUC of at least 0.99 or below 0.55 are trivial for any predictor; this reports the MAE of
P2 and P0 (Gram) and PM (means) on the cells with 0.55 <= AUC < 0.95, with a bootstrap interval over cells
stratified by dataset (as leakage_law.py), next to the counts of trivial cells. Reported, not tested.

    FCL_PROFILE=v2 python experiments/leakage_law_informative.py --out results/deep_prompts/leakage_law_informative.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import leakage_law as LL  # noqa: E402

LO, HI = 0.55, 0.95


def informative(runs, part, pred, n_boot=5000, seed=0):
    cells = LL._cells(runs, part, pred)
    meas = {k: float(np.mean([m for _, m, _ in v])) for k, v in cells.items()}
    keep = [k for k in sorted(cells) if LO <= meas[k] < HI]
    by_ds = {}
    for k in keep:
        by_ds.setdefault(k[0], []).append(abs(meas[k] - float(np.mean([p for _, _, p in cells[k]]))))
    by_ds = {d: np.array(v) for d, v in by_ds.items()}
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(np.concatenate([rng.choice(v, len(v), replace=True) for v in by_ds.values()])))
             for _ in range(n_boot)]
    ae = np.concatenate(list(by_ds.values()))
    return {"cells_all": len(cells), "cells_informative": len(keep),
            "cells_auc_ge_0.99": int(sum(m >= 0.99 for m in meas.values())),
            "cells_auc_below_0.55": int(sum(m < LO for m in meas.values())),
            "mae": float(np.mean(ae)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "max_abs": float(np.max(ae))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "results", "deep_prompts", "leakage_law.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = json.load(open(a.runs))["runs"]
    res = {"post_hoc": "review 08.12; informative cells 0.55 <= measured AUC < 0.95; reported, not tested",
           "gram_p2": informative(runs, "gram", "p2"), "gram_p0": informative(runs, "gram", "p0"),
           "means_pm": informative(runs, "means", "pm")}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
