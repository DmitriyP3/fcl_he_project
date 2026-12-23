"""What each part of the fixed mixture adds (post hoc, from the saved per-image scores).

The fixed mixture is log p(LDA, frozen features) + 0.5 (log p(trained head) + log p(LDA, adapted features)). This script
compares it with its parts and with the mixture without the sums of the frozen features. Final average accuracy: mean
over clinics and tasks.

    python scripts/mixture_parts.py --out results/deep_prompts/mixture_parts_posthoc.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "deep_prompts")
GROUPS = {"ED F": ("scores_equal_F", True), "ED S": ("scores_equal_S", True),
          "BT F": ("scores_backbone2_tuned_F", True), "BT S": ("scores_backbone2_tuned_S", True),
          "OC V": ("scores_order_V_shift", False), "OC B": ("scores_equal_S", False)}
NAME = re.compile(r"(.+)_stream_(deep|lora)(\+tv)?_fed_lr_[\d.]+_threshold_seed_(\d+)\.npz")


def log_p(x):
    x = x.astype(np.float64)
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def parts(z, tv: bool) -> dict:
    frozen, head, adapted = (log_p(z[f"test_{k}"]) for k in ("lda_trval" if tv else "lda", "head", "ldap"))
    seg = z["test_clinic"].astype(int) * 100 + z["test_task"]
    scores = {"head": head, "frozen_lda": frozen, "adapted_lda": adapted, "head_and_adapted": head + adapted,
              "mixture": frozen + 0.5 * (head + adapted)}
    ok = {k: s.argmax(1) == z["test_y"] for k, s in scores.items()}
    return {k: 100 * float(np.mean([v[seg == s].mean() for s in np.unique(seg)])) for k, v in ok.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"status": "post hoc", "written": datetime.now().isoformat(timespec="seconds"), "groups": {}}
    for group, (folder, tv) in GROUPS.items():
        cells = {}
        for f in sorted(glob.glob(os.path.join(ROOT, folder, "*.npz"))):
            m = NAME.match(os.path.basename(f))
            if m and bool(m[3]) == tv:
                size = 150 if "_n150" in m[1] else 1000
                cells.setdefault(f"{m[2]}|{size}", {}).setdefault(int(m[4]), []).append(parts(np.load(f), tv))
        for cell, seeds in cells.items():
            mean = {k: float(np.mean([r[k] for rs in seeds.values() for r in rs])) for k in rs_keys(seeds)}
            gain = [float(np.mean([r["mixture"] - r["head_and_adapted"] for r in rs])) for rs in seeds.values()]
            res["groups"][f"{group}|{cell}"] = {
                "mean_faa": mean, "frozen_sums_add_pp": float(np.mean(gain)), "seeds": len(gain),
                "seeds_positive": int(sum(g > 0 for g in gain))}
            print(group, cell, {k: round(v, 1) for k, v in mean.items()}, f"{np.mean(gain):+.2f}")
    equal = {s: [v["frozen_sums_add_pp"] for k, v in res["groups"].items() if k[:2] in ("ED", "BT") and
                 k.endswith(f"|{s}")] for s in (150, 1000)}
    res["equal_data"] = {str(s): {"mean_pp": float(np.mean(v)), "min_pp": min(v), "max_pp": max(v), "cells": len(v)}
                         for s, v in equal.items()}
    print(res["equal_data"])
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def rs_keys(seeds):
    return next(iter(seeds.values()))[0].keys()


if __name__ == "__main__":
    main()
