#!/usr/bin/env python3
"""Is the gain of the fixed mixture only a badly tuned model? Statistics of the runs of size_skew.py at two rates.

    python experiments/rate_sensitivity.py --scores DIR [DIR ...] --rates 0.003 0.01 --seeds 181-184 --out FILE

For every clinic size, class mix and trained part: accuracy at both learning rates; gain = mixture minus trained model
at the rate where the trained model is the more accurate one ON THE TEST IMAGES (the choice favours the trained model
and is repeated inside every bootstrap sample). Paired bootstrap over seeds and test images as in size_skew.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confirm_stats as CS
import size_skew as S

MODELS = ("network", "sums", "mixture")
RX = re.compile(r"^(?P<setup>.+?)_stream_(?P<tag>[a-z0-9+]+)_fed_lr_(?P<lr>[0-9.e-]+)_threshold"
                r"_seed_(?P<seed>\d+)\.npz$")


def load(dirs, seeds, rates):
    """{(cell, unit, rate, setting): [run of every seed]}; the same run may lie in several folders."""
    cell = {r: c for c, r in S.CELLS.items()}
    unit = {t: u for u, t in S.UNITS.items()}
    out = {}
    for f in sorted(g for d in dirs for g in glob.glob(os.path.join(d, "*.npz"))):
        m = RX.match(os.path.basename(f))
        if not m or int(m["seed"]) not in seeds or float(m["lr"]) not in rates or m["tag"] not in unit:
            continue
        s, reg = m["setup"].split("_", 1)
        key = (cell[reg], unit[m["tag"]], float(m["lr"]), s)
        if int(m["seed"]) in out.setdefault(key, {}):
            continue
        d = np.load(f)
        seg = np.unique(d["test_clinic"].astype(int) * 100 + d["test_task"], return_inverse=True)[1]
        out[key][int(m["seed"])] = (S.scores(d), seg, d["test_row"].astype(int))
    return out


def effects(t):
    """t: rate -> (network, sums, mixture)."""
    best = max(t, key=lambda r: t[r][0])
    return {"gain_at_best_rate_of_the_model": t[best][2] - t[best][0],
            "best_mixture_minus_best_model": max(v[2] for v in t.values()) - t[best][0],
            **{f"gain at {r:g}": v[2] - v[0] for r, v in t.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--rates", nargs="+", type=float, default=[0.003, 0.01])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--cells", nargs="+", default=list(S.CELLS), choices=list(S.CELLS))
    ap.add_argument("--units", nargs="+", default=list(S.UNITS), choices=list(S.UNITS))
    ap.add_argument("--started", default="")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = CS.seeds_arg(a.seeds)
    runs = load(a.scores, seeds, a.rates)
    n_img = {}
    for c in a.cells:
        for u in a.units:
            for r in a.rates:
                for s in S.SETS:
                    got = runs.get((c, u, r, s), {})
                    if sorted(got) != seeds:
                        raise SystemExit(f"{c} {u} rate {r} {s}: runs missing, found {sorted(got)}")
                    ds = S.dataset(s)
                    n_img[ds] = max(n_img.get(ds, 0), 1 + max(int(x[2].max()) for x in got.values()))
    rng = np.random.default_rng(0)

    def table(c, u, w, pick):
        """The two rates share the drawn seeds and images."""
        return {r: np.mean([np.mean([[CS.weighted_faa(x[0][m], x[1], w[S.dataset(s)][x[2]]) for m in MODELS]
                                     for x in (runs[c, u, r, s][k] for k in pick[s])], 0) for s in S.SETS], 0)
                for r in a.rates}
    ones = {d: np.ones(n) for d, n in n_img.items()}
    res = {"protocol": "results/deep_prompts/size_skew_protocol_amendment4.json", "runs_started": a.started,
           "stats_written": datetime.now().isoformat(timespec="seconds"), "seeds": a.seeds, "rates": a.rates,
           "n_boot": a.n_boot, "cells": {}}
    ps = {}
    for u in a.units:
        for c in a.cells:
            t0 = table(c, u, ones, {s: seeds for s in S.SETS})
            point = effects(t0)
            boot = {k: np.empty(a.n_boot) for k in point}
            for b in range(a.n_boot):
                w = {d: rng.poisson(1.0, n).astype(np.float64) for d, n in n_img.items()}
                pick = {s: [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))] for s in S.SETS}
                for k, v in effects(table(c, u, w, pick)).items():
                    boot[k][b] = v
            key = f"{u} | {c}"
            res["cells"][key] = {
                "accuracy": {f"{r:g}": dict(zip(MODELS, (100 * v).tolist())) for r, v in t0.items()},
                "effects": {k: {"pp": 100 * float(point[k]),
                                "ci95_pp": [100 * float(np.percentile(boot[k], q)) for q in (2.5, 97.5)],
                                "p": float(min(1.0, 2 * min((boot[k] <= 0).mean(), (boot[k] >= 0).mean())))}
                            for k in point}}
            if c != "1000 even":
                ps[key] = res["cells"][key]["effects"]["gain_at_best_rate_of_the_model"]["p"]
    adj = CS.holm(ps)
    for key, v in res["cells"].items():
        e = v["effects"]["gain_at_best_rate_of_the_model"]
        if key in adj:
            e.update(p_holm=adj[key], supported=bool(e["pp"] > 0 and adj[key] < 0.05))
        print(f"{key}: {e['pp']:+.2f} [{e['ci95_pp'][0]:+.2f}; {e['ci95_pp'][1]:+.2f}] {e.get('supported', '')}  "
              + "  ".join(f"{r}: " + "/".join(f"{x:.1f}" for x in t.values()) for r, t in v["accuracy"].items()))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
