"""Statistics of share_forgery amendments 6 and 8 (t < N, a second decrypting set of one sum): SF2d-before,
SF2d-after and SF3d from the run files of experiments/share_forgery.py --attack crossset.

    python scripts/share_forgery_crossset_stats.py --before B.json --after A.json --out stats.json
"""
from __future__ import annotations

import argparse
import json
import time


def ub(k, n):
    """Clopper-Pearson 95 % upper bound of a failure rate with k failures in n runs (k = 0 only)."""
    return round(1 - 0.025 ** (1 / n), 3) if k == 0 and n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B = json.load(open(a.before))["runs"]
    A = json.load(open(a.after))["runs"]
    sb = [bool(r["R2"].get("SF2d_before_met")) for r in B]
    sa = [bool(r["R2"].get("SF2d_after_met")) for r in A]
    hon = [max(r["R1"]["rel_err_every_clinic"].values()) for r in A]
    cost = []
    for r in A:
        r1 = r["R1"]
        c = max(r1["commit_s"]) + max(r1["reveal_s"]) + max(r1["apply_checks_s"])
        cost.append(c)
    out = {
        "computed": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs_started": {"before": [r["start"] for r in B], "after": [r["start"] for r in A]},
        "runs": [{"dataset": r["dataset"], "seed": r["seed"], "clinics": r["clinics"], "t": r["t"], "pq": r["pq"]}
                 for r in A],
        "SF2d_before": {"supported": len(B) == 4 and all(sb), "met": f"{sum(sb)}/{len(B)}",
                        "max_rel_err_vs_target": max(max(r["R2"]["rel_err_vs_target"].values()) for r in B),
                        "min_rel_err_vs_honest_sum": min(min(r["R2"]["rel_err_vs_honest_sum"].values()) for r in B),
                        "max_learned_sum_rel_err": max(r["R2"]["learned_sum_rel_err"] for r in B)},
        "SF2d_after": {"supported": len(A) == 4 and all(sa), "met": f"{sum(sa)}/{len(A)}",
                       "failure_rate_95_upper": ub(len(A) - sum(sa), len(A)),
                       "set_named_in_every_refusal": all(r["R2"]["refusal_names_round_set"] for r in A),
                       "models_stayed_at_round_1": all(all(v == 1 for v in r["R2"]["rounds_after"].values())
                                                       for r in A)},
        "SF3d": {"supported": len(A) == 4 and max(hon) <= 1e-6 and max(cost) <= 1.0,
                 "max_honest_rel_err": max(hon), "max_added_cost_s": max(cost),
                 "mean_added_cost_s": sum(cost) / len(cost)},
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
