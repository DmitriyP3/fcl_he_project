"""Verdicts SF2c-before, SF2c-after and SF3c of share_forgery_protocol_amendment4 (a commitment re-signed after the
others revealed; signed reveal receipts as the fix).

    python scripts/share_forgery_resign_stats.py --before B.json --after A.json --after-browser AB.json \
        --out results/deep_prompts/share_forgery_resign_stats.json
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


def accepted(r):
    """SF2c-before for one run: every honest clinic applied the forged result."""
    R = r["R2"]
    return bool(R.get("applied_everywhere") and all(x <= 1e-6 for x in R["rel_err_vs_target"].values())
                and all(x >= 0.1 for x in R["rel_err_vs_honest_sum"].values()))


def refused(r):
    """SF2c-after for one run: every honest clinic refused, named the attacker, and stayed at round 1."""
    R = r["R2"]
    return bool(R.get("all_refused") and all(x == 1 for x in R["rounds_after"].values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--after-browser", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bf, af, ab = load(a.before), load(a.after), load(a.after_browser)
    assert all(r.get("attack") == "resign" for r in bf + af + ab), "runs without --attack resign"
    honest = [max(r["R1"]["rel_err_all_honest"].values()) for r in af + ab]
    cn = [c for r in af for c in cost(r)]
    cb = [c for r in ab for c in cost(r)]
    v = {
        "SF2c-before": all(accepted(r) for r in bf) and len(bf) == 4,
        "SF2c-after": all(refused(r) for r in af + ab) and len(af) == 4 and len(ab) == 2,
        "SF3c": (all(r["R1"]["steps_ok"] for r in af + ab) and max(honest) <= 1e-6 and max(cn) <= 1.0
                 and max(cb) <= 3.0),
        "SF2-regression": "tests/test_share_commit.py (pytest)",
    }
    out = {
        "protocol": "share_forgery_protocol_amendment4.json (amendment 5 fixes the code hashes)",
        "stats_written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs_started": {k: [r["start"] for r in x] for k, x in (("before", bf), ("after", af),
                                                                 ("after_browser", ab))},
        "runs": {k: [spec(r) for r in x] for k, x in (("before", bf), ("after", af), ("after_browser", ab))},
        "tool_root": {"before": sorted({r["tool_root"] for r in bf}), "after": sorted({r["tool_root"] for r in af})},
        "before": {"accepted": [accepted(r) for r in bf],
                   "rel_err_vs_target_max": max(x for r in bf for x in r["R2"]["rel_err_vs_target"].values()),
                   "rel_err_vs_honest_sum_min": min(x for r in bf for x in r["R2"]["rel_err_vs_honest_sum"].values()),
                   "learned_sum_rel_err_max": max(r["R2"]["learned_sum_rel_err"] for r in bf)},
        "after": {"refused_native": [refused(r) for r in af], "refused_browser": [refused(r) for r in ab],
                  "messages": [m for r in af + ab for g, m in r["R2"]["messages"] if not g][:4],
                  "honest_rel_err_max": max(honest),
                  "added_s_native_max": max(cn), "added_s_browser_max": max(cb),
                  "added_s_native_mean": sum(cn) / len(cn), "added_s_browser_mean": sum(cb) / len(cb)},
        "verdict": v,
    }
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(v))


if __name__ == "__main__":
    main()
