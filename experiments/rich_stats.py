#!/usr/bin/env python3
"""Statistics of results/deep_prompts/confirm_rich_protocol.json: method 2 on richer frozen features
(experiments/rich_method2.py) against the stored per-image scores of the iterative runs, with the bootstrap of
experiments/confirm_stats.py (seeds and test images).

    python experiments/rich_stats.py --scores results/deep_prompts/scores_confirm2 \
        --rich results/deep_prompts/scores_rich_confirm2 --seeds 31-40 \
        --out results/deep_prompts/confirm_rich_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confirm_stats as CS  # noqa: E402

PRIMARY = {
    "M1 rich method 2 vs LoRA (non-inferiority, margin 1 pp)": (("lora", "rich"), ("lora", "head")),
    "M2 rich method 2 vs method 2 on the current features": (("lora", "rich"), ("lora", "cls12")),
}
SECONDARY = {
    "variant B (blocks 6, 9, 12) vs LoRA": (("lora", "richB"), ("lora", "head")),
    "rich method 2 vs prompts (method 1 head)": (("deep", "rich"), ("deep", "head")),
    "rich method 2 vs the hybrid over prompts": (("deep", "rich"), ("deep", "mix-r2")),
    "rich method 2 vs the hybrid over LoRA": (("lora", "rich"), ("lora", "mix-r2")),
    "rich method 2 vs the whole network": (("full", "rich"), ("full", "head")),
    "rich method 2 vs LoRA trained on training + validation images": (("lora+tv", "rich"), ("lora+tv", "head")),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--rich", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--crypto", default="deep=threshold,lora=threshold,full=plaintext,lora+tv=threshold")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    crypto = dict(x.split("=") for x in args.crypto.split(","))
    runs = CS.load_runs(args.scores, CS.seeds_arg(args.seeds), crypto)
    n_added = 0
    for setting, kinds in runs.items():
        for kind, by_seed in kinds.items():
            for seed, d in by_seed.items():
                f = os.path.join(args.rich, f"{setting}_plaintext_seed_{seed}.npz")
                if not os.path.exists(f):
                    continue
                r = np.load(f)
                for k in ("test_row", "test_y", "test_clinic", "test_task"):
                    if not np.array_equal(r[k], d[k]):
                        raise SystemExit(f"{setting} {kind} seed {seed}: {k} differs from the stored run")
                for k in ("test_cls12", "test_rich", "test_richB"):
                    d[k] = r[k]
                n_added += 1
    print(f"rich scores attached to {n_added} stored runs")
    res = {"seeds": args.seeds, "n_boot": args.n_boot, "settings": sorted(runs),
           "primary": CS.compare(runs, PRIMARY, args.n_boot, seed=21),
           "secondary": CS.compare(runs, SECONDARY, args.n_boot, seed=22)}
    for size in ("n1000", "n400", "n150_noniid"):
        sub = {k: v for k, v in runs.items() if k.endswith("_" + size)}
        if sub:
            res[f"by_size_{size}"] = CS.compare(sub, PRIMARY, args.n_boot, seed=23)
    for part in ("primary", "secondary"):
        for v in res[part].values():                         # dataset level: mean over the sizes of a dataset
            by_ds = {}
            for s, x in v["per_setting"].items():
                by_ds.setdefault(s.split("_")[0], []).append(x["diff_pp"])
            v["datasets"] = {d: float(np.mean(x)) for d, x in by_ds.items()}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    for part in ("primary", "secondary") + tuple(f"by_size_{s}" for s in ("n1000", "n400", "n150_noniid")):
        if part not in res:
            continue
        print(f"== {part}")
        for k, v in res[part].items():
            p = v["pooled"]
            ds = v.get("datasets")
            print(f"  {k}: {p['diff_pp']:+.2f} pp [{p['ci95_pp'][0]:+.2f}; {p['ci95_pp'][1]:+.2f}], p {p['p']:.4f}, "
                  f"settings won {p['settings_won']}/{p['settings']}"
                  + (", datasets: " + ", ".join(f"{d} {x:+.2f}" for d, x in ds.items()) if ds else ""))


if __name__ == "__main__":
    main()
