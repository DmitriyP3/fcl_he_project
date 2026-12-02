"""Membership leakage of the one-shot sums to a participating clinic as a function of the feature dimension.

The same attack as Section 17.7 (core.analytic.membership_attack: five scores including a calibrated attacker with
own data; the reported value is the best of them) on the decrypted sums G, C of the other clinics, for three feature
sets of the frozen ViT-Small (experiments/rich_method2.py): the [CLS] token of block 12 (384-d, used everywhere in
the paper), the [CLS] tokens of blocks 6/9/12 (1152-d) and the [CLS] token and mean patch token after blocks 9 and
12 (1536-d). Training pools of the development test-set split (MedMNIST datasets of Section 19) and of the fresh
datasets (OCTMNIST, PneumoniaMNIST); clinics of 150 and 500 images, three clinics, five seeds, with and without DP
(epsilon 8 on the sums, as in core.analytic).

Exploratory: no protocol was fixed for it; it reports a risk of richer statistics, not a claim of accuracy.

    python experiments/leak_dimension.py --out results/rich/leak_dimension.json
"""
import argparse
import json
import os
import sys

import numpy as np

os.environ.setdefault("FCL_PROFILE", "v2")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import rich_method2 as RM  # noqa: E402

from core.analytic import membership_attack  # noqa: E402

POOLS = {"dev": ["bloodmnist", "pathmnist", "organamnist", "dermamnist", "tissuemnist"],
         "fresh": ["octmnist", "pneumoniamnist"]}
DIMS = {"cls12": 384, "richB": 1152, "rich": 1536}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "rich", "leak_dimension.json"))
    ap.add_argument("--pools", nargs="+", default=list(POOLS))
    ap.add_argument("--sizes", nargs="+", type=int, default=[150, 500])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = {}
    for pool in a.pools:
        for flag in POOLS[pool]:
            z = dict(np.load(os.path.join(ROOT, "data", "features_rich_v2", f"{flag}_{pool}.npz")))
            y = z["ytr"]
            for kind in DIMS:
                X = RM.combine({k[3:]: z[k] for k in z if k.startswith("tr_")}, kind)
                for n in a.sizes:
                    for eps in (None, 8.0):
                        r = [membership_attack(X, y, seed, n, 3, n_targets=300, dp_eps=eps) for seed in a.seeds]
                        key = f"{flag}|{kind}|n{n}|eps{eps}"
                        res[key] = {"dim": DIMS[kind], "seeds": a.seeds,
                                    "auc_best": float(np.mean([x["auc_best"] for x in r])),
                                    "tpr1_best": float(np.mean([x["tpr1_best"] for x in r]))}
                        print(key, res[key], flush=True)
                json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
