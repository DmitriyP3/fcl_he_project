"""Descriptive numbers of the attack-suite confirmation that the paper needs beyond the pre-specified statistics.

Reads results/deep_prompts/attack_suite/A_*.json (and, if present, the part-B statistics) and writes
results/deep_prompts/attack_suite_numbers.json: runs in which the strongest attack on everything a participant
decrypts in the two-sided masked solve is below the strongest attack on the decrypted sums, per-regime means,
per-dataset ranges and largest single runs. Nothing here is a test; the hypotheses are in attack_suite_A_stats.json.
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "deep_prompts")
PRIMARY = ("n1000", "n150_noniid", "n150_c10", "cls_n1000", "cls_n150_noniid")


def part_a(paths):
    runs = [r for p in paths for r in json.load(open(p, encoding="utf-8"))["runs"]]
    prim = [r for r in runs if r["regime"] in PRIMARY]
    out = {"runs": len(runs), "primary_runs": len(prim),
           "lower_than_sums": int(sum(r["worst_all"] < r["worst_R0_all"] for r in prim)),
           "equal_to_sums": int(sum(r["worst_all"] == r["worst_R0_all"] for r in prim)),
           "worst_all_mean": float(np.mean([r["worst_all"] for r in prim])),
           "worst_R0_all_mean": float(np.mean([r["worst_R0_all"] for r in prim])),
           "worst_classifier_mean": float(np.mean([r["worst_classifier"] for r in prim])),
           "worst_classifier_before_mean": float(np.mean([r["worst_classifier_before"] for r in prim])),
           "max_run_worst_all": float(max(r["worst_all"] for r in prim)),
           "per_regime": {}}
    for rg in sorted({r["regime"] for r in runs}):
        rr = [r for r in runs if r["regime"] == rg]
        per_ds = {}
        for ds in sorted({r["dataset"] for r in rr}):
            x = [r for r in rr if r["dataset"] == ds]
            per_ds[ds] = {"worst_all": float(np.mean([r["worst_all"] for r in x])),
                          "worst_R0_all": float(np.mean([r["worst_R0_all"] for r in x])),
                          "worst_classifier": float(np.mean([r["worst_classifier"] for r in x]))}
        rho = [(r["worst_all"] - 0.5) / (r["worst_R0_all"] - 0.5) for r in rr if r["worst_R0_all"] > 0.5]
        out["per_regime"][rg] = {
            "runs": len(rr),
            "worst_all": float(np.mean([r["worst_all"] for r in rr])),
            "worst_R0_all": float(np.mean([r["worst_R0_all"] for r in rr])),
            "worst_classifier_before": float(np.mean([r["worst_classifier_before"] for r in rr])),
            "worst_classifier": float(np.mean([r["worst_classifier"] for r in rr])),
            "worst_extra": float(np.mean([r["worst_extra"] for r in rr])),
            "worst_all_lo": min(v["worst_all"] for v in per_ds.values()),
            "worst_all_hi": max(v["worst_all"] for v in per_ds.values()),
            "max_run": float(max(r["worst_all"] for r in rr)),
            "lower_than_sums": int(sum(r["worst_all"] < r["worst_R0_all"] for r in rr)),
            "rho_mean": float(np.mean(rho)) if rho else None,
            "tpr1_classifier": float(np.mean([r["tpr1_worst_classifier"] for r in rr])),
            "extra_p_below_005": int(sum(r["worst_extra_p"] < 0.05 for r in rr)),
            "extra_strongest": int(sum(r["worst_extra"] > r["worst_classifier"] for r in rr)),
            "per_dataset": per_ds}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "attack_suite_numbers.json"))
    a = ap.parse_args()
    out = {"A": part_a(sorted(glob.glob(os.path.join(RES, "attack_suite", "A_*.json"))))}
    for k in ("primary", "replication"):
        p = os.path.join(RES, f"attack_suite_B_{k}_stats.json")
        if os.path.exists(p):
            out[f"B_{k}"] = json.load(open(p, encoding="utf-8"))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    A = out["A"]
    print(f"A: lower than sums in {A['lower_than_sums']}/{A['primary_runs']} primary runs; "
          f"{A['worst_R0_all_mean']:.3f} -> {A['worst_all_mean']:.3f}; max run {A['max_run_worst_all']:.3f}")
    for rg, v in A["per_regime"].items():
        print(f"  {rg}: {v['worst_R0_all']:.3f} -> {v['worst_all']:.3f} "
              f"({v['worst_all_lo']:.2f}-{v['worst_all_hi']:.2f}; "
              f"max {v['max_run']:.2f}), lower {v['lower_than_sums']}/{v['runs']}, rho {v['rho_mean']}, "
              f"extra strongest {v['extra_strongest']}, tpr1 {v['tpr1_classifier']:.3f}")


if __name__ == "__main__":
    main()
