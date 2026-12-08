"""Hypotheses V1-V4 of sum_check amendment 3 from the confirmation result files.

    python experiments/sum_check_adaptive_stats.py --adaptive results/deep_prompts/sum_check_adaptive.json \
        --sim results/deep_prompts/sum_check_sim_v2.json --e2e results/deep_prompts/sum_check_adaptive_e2e.json \
        --out results/deep_prompts/sum_check_adaptive_stats.json

V1  indef0.5, indef1, indef2: rejected by the new check in every round of every cell
V2  sum_check_sim.py rerun with the new check: no false alarm on honest rounds (with and without DP) and boosts
    2, 3, 5, 10 (labels true or shifted) rejected in >= 99 % of rounds, in every cell
V3  end to end (native and browser): every honest clinic refuses the indef1 round, is blocked, refuses later steps
V4  honest sums with fewer images than dimensions and noise sd 1e-6 pass the new check in every draw of every cell
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sum_check_stats as SCS  # noqa: E402

INDEF = ("indef0.5", "indef1", "indef2")
REPORTED = ("boost2_flip", "reshape0.5", "reshape0.9", "dup")
FIELDS = ("check_reject", "old_check_reject", "holdout_reject", "harmful", "harmful_missed_by_both",
          "harmful_missed_by_old_and_holdout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adaptive", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--e2e", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ad = json.load(open(a.adaptive))
    rows = ad["rows"]
    v1 = {c: {k: r[k]["check_reject"] for k in INDEF} for c, r in rows.items()}
    sim = SCS.sim_stats(json.load(open(a.sim)))
    e2e = json.load(open(a.e2e))
    runs = e2e["native"] + e2e["browser"]
    v3 = [{"run": f"{'browser' if r['browser'] else 'native'}:{r['dataset']}:{r['seed']}:{r['clinics']}:{int(r['pq'])}",
           "holds": bool(r["V3"]), **{k: r["R2"][k] for k in ("before_apply_ok", "all_refused_psd", "all_blocked",
                                                              "later_refused")},
           "r1_sum_check_passed": r["R1"]["sum_check_passed_everywhere"]} for r in runs]
    v4 = ad["v4"]
    res = {"protocol": "sum_check_protocol.json + amendments 1-3 (+ 4)",
           "V1": {"holds": all(x >= 1.0 for r in v1.values() for x in r.values()), "per_cell": v1,
                  "old_check_reject": {c: {k: r[k]["old_check_reject"] for k in INDEF} for c, r in rows.items()}},
           "V2": {"holds": bool(sim["U1"]["holds"] and sim["U2"]["holds"]), "U1": sim["U1"], "U2": sim["U2"],
                  "U3_reported": sim["U3"], "weak_boosts_reported": sim["weak_boosts_reported"],
                  "dp_boost_reported": sim["dp_boost_reported"], "honest_ratio_quad_max": sim["honest_ratio_quad_max"]},
           "V3": {"holds": bool(runs) and all(x["holds"] for x in v3), "rows": v3,
                  "native_runs": len(e2e["native"]), "browser_runs": len(e2e["browser"])},
           "V4": {"holds": all(v["new_pass"] >= 1.0 for v in v4.values()), "per_cell": v4},
           "reported": {c: {k: {f: r[k][f] for f in FIELDS} for k in REPORTED} for c, r in rows.items()},
           "max_harmful_missed_by_both": {k: max(r[k]["harmful_missed_by_both"] for r in rows.values())
                                          for k in REPORTED + INDEF}}
    for k in ("V1", "V2", "V3", "V4"):
        print(k, "holds" if res[k]["holds"] else "DOES NOT HOLD")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
