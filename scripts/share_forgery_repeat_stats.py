"""Verdicts SF1-R and SF3-R of share_forgery_protocol_amendment2 (the repeat with the corrected experiment).

    python scripts/share_forgery_repeat_stats.py --before B.json --after A.json \
        --out results/deep_prompts/share_forgery_repeat_stats.json
"""
import argparse
import json
import time


def load(p):
    return json.load(open(p, encoding="utf-8"))["runs"]


def spec(r):
    return f"{r['dataset']}:{r['seed']}:{r['clinics']}:{int(r['pq'])}"


def cost(r):
    """Added seconds per clinic and round: commit + reveal + the share checks of apply (as in SF3)."""
    R = r["R1"]
    return [sum(x or 0 for x in t) for t in zip(R["commit_s"], R["reveal_s"], R["apply_checks_s"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    before, after = load(a.before), load(a.after)
    sf1 = [bool(r["R2"].get("SF1_met") and r["R2"].get("count_and_sum_check_passed")) for r in before]
    sf3 = [r["R1"]["steps_ok"] and max(r["R1"]["rel_err_all_honest"].values()) <= 1e-6 for r in after]
    cn = [c for r in after for c in cost(r)]
    out = {
        "protocol": "share_forgery_protocol_amendment2.json (repeat; amendment 3 fixes the code hashes)",
        "stats_written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs_started": {"before": [r["start"] for r in before], "after": [r["start"] for r in after]},
        "runs": {"before": [spec(r) for r in before], "after": [spec(r) for r in after]},
        "declared_vs_reference_rows": {"before": [[r["R1"]["declared"], sum(r["R1"]["reference_rows"].values())]
                                                  for r in before],
                                       "after": [[r["R1"]["declared"], sum(r["R1"]["reference_rows"].values())]
                                                 for r in after]},
        "SF1-R": {"met_per_run": sf1, "supported": len(sf1) == 4 and all(sf1),
                  "rel_err_vs_target_max": max(x for r in before for x in r["R2"]["rel_err_vs_target"].values()),
                  "rel_err_vs_honest_sum_min": min(x for r in before
                                                   for x in r["R2"]["rel_err_vs_honest_sum"].values())},
        "SF3-R": {"honest_round_ok_per_run": sf3,
                  "rel_err_all_honest_max": max(x for r in after for x in r["R1"]["rel_err_all_honest"].values()),
                  "added_s_native_max": max(cn), "supported": len(sf3) == 4 and all(sf3) and max(cn) <= 1.0},
        "SF2a_in_repeat": [r["R2"].get("SF2a_met") for r in after],
    }
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out[k]["supported"] for k in ("SF1-R", "SF3-R")}))


if __name__ == "__main__":
    main()
