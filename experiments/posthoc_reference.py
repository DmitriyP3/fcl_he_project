"""Post hoc (after the review of 01.12 night): how strong is the reference of the rounds comparisons?

Prompts alone with fifteen rounds per task (the reference of R1 and F2) against LoRA with five rounds, with the same
bootstrap over seeds and test images as the confirmations (experiments/confirm_stats.compare). Nothing is retrained.

    python experiments/posthoc_reference.py --out results/deep_prompts/posthoc_reference.json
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

PAIRS = {"prompts alone, 15 rounds vs LoRA, 5 rounds": (("deep+r15", "head"), ("lora", "head")),
         "prompts alone, 15 rounds vs hybrid over prompts, 3 rounds": (("deep+r15", "head"), ("deep+r3", "mix-r2"))}
SOURCES = {
    "third confirmation (OCT, Pneumonia)": ("results/deep_prompts/scores_confirm3", "41-45",
                                            {"deep+r15": "plaintext", "deep+r3": "plaintext", "lora": "threshold"}),
    "fourth confirmation (OrganC, OrganS)": ("results/deep_prompts/scores_confirm4", "61-66",
                                             {"deep+r15": "plaintext", "deep+r3": "threshold", "lora": "threshold"}),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"status": "post hoc, after the review of 01.12 night; same bootstrap as the confirmations"}
    for name, (scores, seeds, crypto) in SOURCES.items():
        runs = load_runs(os.path.join(ROOT, scores), seeds_arg(seeds), crypto)
        out[name] = compare(runs, PAIRS, a.n_boot, seed=11)
        for k, v in out[name].items():
            p = v["pooled"]
            print(f"{name}: {k}: {p['diff_pp']:+.2f} [{p['ci95_pp'][0]:+.2f}; {p['ci95_pp'][1]:+.2f}] "
                  f"p {p['p']:.4f}, {p['settings_won']}/{p['settings']}")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
