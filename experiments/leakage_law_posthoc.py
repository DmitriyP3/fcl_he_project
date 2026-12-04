#!/usr/bin/env python3
"""Leakage law, post hoc (review 11): how the plug-in predictor P2 of experiments/leakage_law.py behaves when its
reference images are not an ideal sample of the participants' distribution, against a direct-simulation baseline, and
the design rule n* with smaller ridge values. The measured AUCs are those of results/deep_prompts/leakage_law.json
(the confirmed runs); nothing there is recomputed except where stated.

Parts (d = 384 cells of the leverage attack, seed-averaged as in the confirmed analysis):
  shift    P2 with 3000 reference images from ANOTHER dataset (every other dataset of the six and BloodMNIST);
           same-modality pairs (the three OrganMNIST views) reported apart from cross-modality pairs.
  own      P2 from the images of ONE clinic only (150, 300 or 1000 images of the target distribution, disjoint from
           the pool): no public data at all. Reported: MAE, signed error, share of cells with prediction >= measured
           - 0.02 (on the safe side).
  direct   baseline: simulate the attack itself on the 3000 reference images (members n of them, non-members the
           rest), where n + min(n, 500) <= 3000; MAE against the measured AUC, compared with P2 on the same cells.
  rule     n* recomputed with lambda in {1e-4, 1e-3, 0.01, 1, 10} and the worst AUC over that grid measured at n*
           (where the pool has enough images), per seed.

    FCL_PROFILE=v2 python experiments/leakage_law_posthoc.py --out results/deep_prompts/leakage_law_posthoc.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decrypt_model_privacy as DMP  # noqa: E402
import leakage_law as L  # noqa: E402

SOURCES = list(L.DATASETS) + ["bloodmnist"]
ORGANS = {"organamnist", "organcmnist", "organsmnist"}
OWN_SIZES = (150, 300, 1000)
LAMS_EXT = [1e-4, 1e-3, 0.01, 1.0, 10.0]


def measured_cells(path):
    runs = json.load(open(path))["runs"]
    cells = {}
    for r in runs:
        for c in r["gram"]:
            if c["d"] == 384:
                cells.setdefault((r["dataset"], c["n"], c["lam"]), []).append(c["measured"])
    return {k: float(np.mean(v)) for k, v in cells.items()}, runs


def shuffled(flag, seed):
    F0, y0 = DMP.features(flag)
    o = np.random.default_rng(seed).permutation(len(F0))
    return F0[o], y0[o]


def summarize(err):
    e = np.array(err)
    return {"mae": float(np.abs(e).mean()), "max_abs": float(np.abs(e).max()), "signed_pred_minus_meas":
            float(e.mean()), "safe_side_share": float(np.mean(e >= -0.02)), "cells": int(len(e))}


def part_shift(meas):
    out = {}
    for src in SOURCES:
        F, _ = shuffled(src, L.SEEDS[0])
        public, plug = F[:L.N_PUBLIC], F[:L.N_PLUGIN]
        for tgt in L.DATASETS:
            if tgt == src:
                continue
            err = [L.p2_gram(public, plug, n, lam) - m for (ds, n, lam), m in meas.items() if ds == tgt]
            out[f"{tgt}<-{src}"] = {**summarize(err), "same_modality": tgt in ORGANS and src in ORGANS}
        print("shift", src, "done", flush=True)
    return out


def part_own_direct(meas, runs):
    """Per seed: own-image P2 (several sizes), P2 with 3000 public images, direct simulation on the 3000 images."""
    acc = {}
    for flag in L.DATASETS:
        for seed in L.SEEDS:
            F, _ = shuffled(flag, seed)
            public = F[:L.N_PUBLIC]
            for ds, n, lam in meas:
                if ds != flag:
                    continue
                for sz in OWN_SIZES:
                    own = public[:sz]
                    acc.setdefault(("own", sz, ds, n, lam), []).append(L.p2_gram(own, own, n, lam))
                if n + min(n, L.MAX_EVAL) <= L.N_PUBLIC:
                    rng = np.random.default_rng([seed, 77, n, int(lam * 1e4)])
                    acc.setdefault(("direct", 0, ds, n, lam), []).append(
                        L.repeated(L.measure_gram, n, L.MAX_EVAL, public, n, lam, rng))
        print("own/direct", flag, "done", flush=True)
    # the confirmed P2 per cell (seed-averaged), for the direct-simulation comparison
    p2 = {}
    for r in runs:
        for c in r["gram"]:
            if c["d"] == 384:
                p2.setdefault((r["dataset"], c["n"], c["lam"]), []).append(c["p2"])
    out = {}
    for sz in OWN_SIZES:
        err = [np.mean(v) - meas[k[2:]] for k, v in acc.items() if k[0] == "own" and k[1] == sz]
        out[f"own{sz}"] = summarize(err)
        per = {}
        for k, v in acc.items():
            if k[0] == "own" and k[1] == sz:
                per.setdefault(k[2], []).append(np.mean(v) - meas[k[2:]])
        out[f"own{sz}"]["per_dataset"] = {ds: summarize(e) for ds, e in per.items()}
    dk = [k for k in acc if k[0] == "direct"]
    out["direct"] = summarize([np.mean(acc[k]) - meas[k[2:]] for k in dk])
    out["p2_same_cells"] = summarize([np.mean(p2[k[2:]]) - meas[k[2:]] for k in dk])
    out["direct_cells_n_max"] = int(max(k[3] for k in dk))
    return out


def part_rule(runs):
    out = {}
    for r in runs:
        flag, seed = r["dataset"], r["seed"]
        F, _ = shuffled(flag, seed)
        public, pool = F[:L.N_PUBLIC], F[L.N_PUBLIC:]
        plug = public[:L.N_PLUGIN]
        old = r["rule"].get("n_star")
        L.LAMS, keep = LAMS_EXT, L.LAMS
        try:
            new = L.rule_n(public, plug)
        finally:
            L.LAMS = keep
        rec = {"n_star_grid3": old, "n_star_grid5": new}
        for tag, n in (("grid3", old), ("grid5", new)):
            if n is not None and n + min(n, L.MAX_EVAL) <= len(pool):
                rng = np.random.default_rng([seed, 999])
                aucs = {str(lam): L.measure_gram(pool, n, lam, rng) for lam in LAMS_EXT}
                rec[f"measured_{tag}"] = aucs
                rec[f"measured_worst_{tag}"] = max(aucs.values())
        out.setdefault(flag, []).append(rec)
        print("rule", flag, seed, rec.get("n_star_grid3"), rec.get("n_star_grid5"),
              rec.get("measured_worst_grid3"), rec.get("measured_worst_grid5"), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--law", default=os.path.join(ROOT, "results", "deep_prompts", "leakage_law.json"))
    ap.add_argument("--parts", nargs="+", default=["shift", "own", "rule"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meas, runs = measured_cells(a.law)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if "shift" in a.parts:
        res["shift"] = part_shift(meas)
        json.dump(res, open(a.out, "w"), indent=1)
    if "own" in a.parts:
        res["own_direct"] = part_own_direct(meas, runs)
        json.dump(res, open(a.out, "w"), indent=1)
    if "rule" in a.parts:
        res["rule"] = part_rule(runs)
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.get("own_direct", {}).items() if "per_dataset" not in str(v)[:20]},
                     indent=1)[:3000])


if __name__ == "__main__":
    main()
