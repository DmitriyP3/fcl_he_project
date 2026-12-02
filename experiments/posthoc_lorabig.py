"""Post hoc (after the review of 01.12 night): the hybrid against a stronger LoRA.

LoRA of the confirmations has rank 4 on the query-key-value projections only. "lorabig" has rank 16 on every linear
layer of every block (qkv, attention output, both MLP layers); its learning rate was chosen by the same pilot rule on
validation images (pilot_lorabig.json). It ran on the test images and seeds of the fourth confirmation (OrganCMNIST,
OrganSMNIST, seeds 61-63) in plaintext; the hybrid over prompts and LoRA of rank 4 are the runs of that confirmation
(threshold CKKS). The same bootstrap over seeds and test images as the confirmations.

    python experiments/posthoc_lorabig.py --out results/deep_prompts/posthoc_lorabig.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from confirm_stats import compare, load_runs, seeds_arg  # noqa: E402

PAIRS = {"hybrid over prompts vs strong LoRA": (("deep", "mix-r2"), ("lorabig", "head")),
         "hybrid over strong LoRA vs strong LoRA": (("lorabig", "mix-r2"), ("lorabig", "head")),
         "strong LoRA vs LoRA": (("lorabig", "head"), ("lora", "head")),
         "hybrid over strong LoRA vs best method 2 (hindsight)": (("lorabig", "mix-r2"), ("lorabig", "m2-best"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = load_runs(os.path.join(ROOT, "results/deep_prompts/scores_confirm4"), seeds_arg("61-63"),
                     {"deep": "threshold", "lora": "threshold", "lorabig": "plaintext"})
    out = {"status": "post hoc, after the review of 01.12 night; protocol lorabig_protocol.json",
           "comparisons": compare(runs, PAIRS, a.n_boot, seed=13)}
    for k, v in out["comparisons"].items():
        p = v["pooled"]
        print(f"{k}: {p['diff_pp']:+.2f} [{p['ci95_pp'][0]:+.2f}; {p['ci95_pp'][1]:+.2f}] p {p['p']:.4f}, "
              f"{p['settings_won']}/{p['settings']}")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
