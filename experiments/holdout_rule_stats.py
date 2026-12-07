"""Hypotheses S1-S3 of tool_guard amendment 2 from experiments/holdout_rule_sim.py.

    python experiments/holdout_rule_stats.py results/deep_prompts/holdout_rule_sim.json \
        results/deep_prompts/holdout_rule_stats.json
"""
from __future__ import annotations

import json
import sys


def main():
    rows = json.load(open(sys.argv[1]))["rows"]
    out = {"source": sys.argv[1], "S1": [], "S2": [], "S3": []}
    for cell, s in rows.items():
        for k, v in s.items():
            m = k.split("|")[0]
            if m in ("poison_0.25", "poison_0.5"):
                l0, l1, l3 = (v[z]["loss_mean"] for z in ("z0", "z1.64", "z3.09"))
                out["S1"].append({"cell": cell, "model": k, "z0": l0, "z1.64": l1, "z3.09": l3,
                                  "holds": l0 <= l1 + 1e-12 and l0 <= l3 + 1e-12})
            if m in ("poison_1", "poison_2"):
                r0 = v["z0"]["reject_rate"]
                out["S2"].append({"cell": cell, "model": k, "reject_z0": r0, "holds": r0 >= 0.99})
            if m == "honest":
                g = v["z0"]["missed_gain_mean"]
                out["S3"].append({"cell": cell, "model": k, "missed_gain_z0": g,
                                  "false_reject_z0": v["z0"]["reject_rate"],
                                  "false_reject_z1.64": v["z1.64"]["reject_rate"],
                                  "test_gap_mean": v["test_gap_mean"], "test_gap_min": v["test_gap_min"],
                                  "holds": g <= 0.005})
    for h in ("S1", "S2", "S3"):
        out[h] = {"rows": out[h], "holds": all(x["holds"] for x in out[h])}
    out["all_hold"] = all(out[h]["holds"] for h in ("S1", "S2", "S3"))
    json.dump(out, open(sys.argv[2], "w", newline="\n"), indent=1)
    print({h: out[h]["holds"] for h in ("S1", "S2", "S3")})
    print("S1 failing cells:", [(x["cell"], x["model"]) for x in out["S1"]["rows"] if not x["holds"]])
    print("S2 min rejection:", min(x["reject_z0"] for x in out["S2"]["rows"]))
    print("S3 max missed gain:", max(x["missed_gain_z0"] for x in out["S3"]["rows"]),
          "max false rejection:", max(x["false_reject_z0"] for x in out["S3"]["rows"]))


if __name__ == "__main__":
    main()
