"""Statistics of backbone2_tuned_protocol: DINO ViT-S/16 with learning rates chosen for it, groups F and S.

Primary, in each group (Holm over the twelve comparisons of both groups):
    E1-E4  as experiments/equal_data_stats.py;
    O1/O2  the fixed mixture over prompts / LoRA trained on all labelled images against LDA from the one-shot sums of
           the same images alone (the comparison of scripts/equal_data_vs_oneshot.py, here registered before the runs).
--group NAME=folder computes one group (the groups can run at the same time), --merge joins them and applies Holm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confirm_stats as CS  # noqa: E402
import equal_data_stats as E  # noqa: E402
from equal_data_vs_oneshot import METHODS  # noqa: E402

PRIMARY = dict(E.PRIMARY)
PRIMARY["O1 fixed mixture over prompts+tv vs sums alone"] = (("deep+tv", "fixmixtv"), ("deep+tv", "lda_trval"))
PRIMARY["O2 fixed mixture over LoRA+tv vs sums alone"] = (("lora+tv", "fixmixtv"), ("lora+tv", "lda_trval"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", help="NAME=folder of per-image scores")
    ap.add_argument("--seeds")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--started", default="")
    ap.add_argument("--merge", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.merge:
        res = {"protocol": "results/deep_prompts/backbone2_tuned_protocol.json", "runs_started": a.started,
               "stats_written": datetime.now().isoformat(timespec="seconds"), "groups": {}}
        for f in a.merge:
            res["groups"].update(json.load(open(f, encoding="utf-8")))
        ps = {f"{g}: {k}": v["pooled"]["p"] for g, o in res["groups"].items() for k, v in o["primary"].items()}
        adj = CS.holm(ps)
        for g, o in res["groups"].items():
            for k, v in o["primary"].items():
                p = v["pooled"]
                p["p_holm"] = adj[f"{g}: {k}"]
                p["supported"] = bool(p["diff_pp"] > 0 and p["p_holm"] < 0.05)
                print(f"{g} {k}: {p['diff_pp']:+.2f} [{p['ci95_pp'][0]:+.2f}; {p['ci95_pp'][1]:+.2f}] Holm "
                      f"{p['p_holm']:.4f} {'yes' if p['supported'] else 'no'}, settings {p['settings_won']}/"
                      f"{p['settings']}, sign {v['sign_test']['positive']}+/{v['sign_test']['negative']}-")
        res["family"] = len(ps)
    else:
        name, _, folder = a.group.partition("=")
        runs = CS.load_runs(folder, CS.seeds_arg(a.seeds), E.CRYPTO)
        E.add_fixed_mixture(runs)
        out = {"settings": sorted(runs), "seeds": a.seeds, "n_boot": a.n_boot,
               "seeds_per_setting": {k: {t: sorted(v) for t, v in kinds.items()} for k, kinds in sorted(runs.items())}}
        for part, pairs, sd in (("primary", PRIMARY, 0), ("secondary", E.SECONDARY, 1)):
            out[part] = CS.compare(runs, pairs, a.n_boot, seed=sd)
            for k, v in out[part].items():
                v["sign_test"] = E.sign_test(runs, pairs[k])
        faa = {s: {m: {seed: CS.H.faa(CS.predictions(d, meth), d) for seed, d in kinds[k].items()}
                   for m, (k, meth) in METHODS.items()} for s, kinds in runs.items()}
        out["mean_faa"] = {s: {m: float(np.mean(list(x.values()))) for m, x in ms.items()} for s, ms in faa.items()}
        out["min_faa"] = {s: {m: float(np.min(list(x.values()))) for m, x in ms.items()} for s, ms in faa.items()}
        res = {name: out}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
