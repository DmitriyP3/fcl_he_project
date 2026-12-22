"""Post hoc: the fixed mixture of the equal-data test against its other part, LDA from the one-shot sums alone.

The registered comparisons (equal_data_stats.py) test the mixture against the iterative unit trained on the same
labelled images. A mixture is only worth its rounds if it also beats the sums alone, which cost one exchange; this
script measures that on the stored scores (no new training) and lists the mean FAA of every method. It also lists the
runs that collapsed (FAA below half of the best run of the same method and setting).
One group per call, so that the groups can run at the same time; --merge joins the parts.
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import confirm_stats as CS  # noqa: E402
import equal_data_stats as E  # noqa: E402

PAIRS = {}
for _u, _n in (("deep", "prompts"), ("lora", "LoRA")):
    PAIRS[f"fixed mixture over {_n}+tv vs sums alone"] = ((_u + "+tv", "fixmixtv"), (_u + "+tv", "lda_trval"))
    PAIRS[f"{_n}+tv vs sums alone"] = ((_u + "+tv", "head"), (_u + "+tv", "lda_trval"))
METHODS = {"sums alone": ("lora+tv", "lda_trval"), "prompts": ("deep", "head"), "prompts+tv": ("deep+tv", "head"),
           "fixed mixture over prompts+tv": ("deep+tv", "fixmixtv"), "LoRA": ("lora", "head"),
           "LoRA+tv": ("lora+tv", "head"), "fixed mixture over LoRA+tv": ("lora+tv", "fixmixtv")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", help="NAME=folder of per-image scores")
    ap.add_argument("--seeds")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--merge", nargs="+", help="part files to join")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.merge:
        res = {"status": "post hoc, not registered; stored scores of equal_data (F, S) and backbone2 (F_dino)",
               "written": datetime.now().isoformat(timespec="seconds"), "groups": {}}
        for f in a.merge:
            res["groups"].update(json.load(open(f, encoding="utf-8")))
    else:
        name, _, folder = a.group.partition("=")
        runs = CS.load_runs(folder, CS.seeds_arg(a.seeds), E.CRYPTO)
        E.add_fixed_mixture(runs)
        faa = {s: {m: {seed: CS.H.faa(CS.predictions(d, meth), d) for seed, d in kinds[k].items()}
                   for m, (k, meth) in METHODS.items()} for s, kinds in runs.items()}
        bad = [{"setting": s, "method": m, "seed": int(seed), "faa": float(x)}
               for s, ms in faa.items() for m, xs in ms.items() for seed, x in xs.items()
               if x < 0.5 * max(xs.values())]
        cmp_ = CS.compare(runs, PAIRS, a.n_boot, seed=3)
        for k, v in cmp_.items():
            v["sign_test"] = E.sign_test(runs, PAIRS[k])
        res = {name: {"seeds": a.seeds, "n_boot": a.n_boot, "comparisons": cmp_, "collapsed_runs": bad,
                      "mean_faa": {s: {m: float(np.mean(list(x.values()))) for m, x in ms.items()}
                                   for s, ms in faa.items()}}}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
