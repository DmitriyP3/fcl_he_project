"""Verdicts of share_forgery_protocol (SF1-SF4) from the confirmation runs of experiments/share_forgery.py.

    python scripts/share_forgery_stats.py --before B.json --after A.json --after-browser AB.json \
        [--before-browser BB.json] --out results/deep_prompts/share_forgery_stats.json
"""
import argparse
import json
import time


def load(p):
    return json.load(open(p, encoding="utf-8"))["runs"] if p else []


def spec(r):
    return f"{r['dataset']}:{r['seed']}:{r['clinics']}:{int(r['pq'])}" + (" browser" if r["browser"] else "")


def cost(r):
    """Added seconds per clinic and round: commit + reveal + the share checks of apply (in-tool, per clinic)."""
    R = r["R1"]
    return [sum(x or 0 for x in t) for t in zip(R["commit_s"], R["reveal_s"], R["apply_checks_s"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--before-browser", default=None)
    ap.add_argument("--after", required=True)
    ap.add_argument("--after-browser", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    before = load(a.before) + load(a.before_browser)
    after_n, after_b = load(a.after), load(a.after_browser)
    after = after_n + after_b
    sf1 = [r["R2"].get("SF1_met", False) for r in before]
    sf2a = [r["R2"].get("SF2a_met", False) for r in after]
    sf2b = [r["R2"].get("SF2b_met", False) for r in after]
    sf3_ok = [r["R1"]["steps_ok"] and r["R1"]["rel_err_clinic1"] <= 1e-6 for r in after]
    cn = [c for r in after_n for c in cost(r)]
    cb = [cost(r)[0] for r in after_b]                       # clinic 0 is the browser
    cbn = [c for r in after_b for c in cost(r)[1:]]          # the native clinics of the browser runs
    sf4 = []
    for r in after:
        s = r["SF4"]
        sf4.append(s.get("fingerprint_hex_digits") == [64] and s.get("native_ed25519_truncated_refused")
                   and (not r["pq"] or s.get("native_mldsa_truncated_refused"))
                   and (not r["browser"] or s.get("browser_ed25519_truncated_refused")) and s.get("full_accepted"))
    out = {
        "protocol": "share_forgery_protocol.json (+ amendment 1)",
        "stats_written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs_started": {"before": [r["start"] for r in before], "after": [r["start"] for r in after]},
        "runs": {"before": [spec(r) for r in before], "after": [spec(r) for r in after]},
        "SF1": {"met_per_run": sf1, "supported": len(sf1) == 6 and all(sf1),
                "rel_err_vs_target_max": max(x for r in before for x in r["R2"]["rel_err_vs_target"].values()),
                "rel_err_vs_honest_sum_min": min(x for r in before for x in r["R2"]["rel_err_vs_honest_sum"].values()),
                "count_and_sum_check_passed_native": [r["R2"]["count_and_sum_check_passed"] for r in before
                                                      if not r["browser"]]},
        "SF2": {"a_met_per_run": sf2a, "b_met_per_run": sf2b,
                "supported": len(after) == 6 and all(sf2a) and all(sf2b),
                "b_cases": {k: [r["R2"]["SF2b"][k]["refused"] for r in after if k in r["R2"]["SF2b"]]
                            for k in sorted({k for r in after for k in r["R2"]["SF2b"]})},
                "attacker_still_learns_sum_rel_err": [r["R2"]["learned_sum_rel_err"] for r in after]},
        "SF3": {"honest_round_ok_per_run": sf3_ok,
                "rel_err_clinic1_max": max(r["R1"]["rel_err_clinic1"] for r in after),
                "added_s_native_max": max(cn + cbn), "added_s_browser_max": max(cb),
                "added_s_native_median": sorted(cn + cbn)[len(cn + cbn) // 2],
                "reveal_process_wall_s_native_max": max(x for r in after for x in (r["R1"]["reveal_wall_s"] or [])[
                    1 if r["browser"] else 0:]),
                "supported": len(after) == 6 and all(sf3_ok) and max(cn + cbn) <= 1.0 and max(cb) <= 3.0},
        "SF4": {"met_per_run": sf4, "supported": len(after) == 6 and all(sf4),
                "mldsa_runs": sum(1 for r in after if r["pq"])},
    }
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out[k].get("supported") for k in ("SF1", "SF2", "SF3", "SF4")}))


if __name__ == "__main__":
    main()
