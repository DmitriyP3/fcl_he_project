"""Hypotheses of sum_check_protocol (with amendment 1) from the confirmation result files.

    python experiments/sum_check_stats.py --sim results/deep_prompts/sum_check_sim.json \
        --e2e results/deep_prompts/sum_check_e2e.json --size results/deep_prompts/sum_check_size.json \
        --out results/deep_prompts/sum_check_stats.json

U1  honest rounds, without DP and with DP: the check rejects none in every dataset x N cell
U2  boosts 2, 3, 5, 10 of C (labels true or shifted), no DP: the check rejects >= 99 % in every cell
U3  (amendment 1) boosts 2, 3, 5, 10, no DP: harmful and missed by both checks <= 1 % in every cell
E1  honest rounds applied everywhere (browser included), rel. error <= 1e-6, sum check passed; DP round applied
E2  boosted round: every honest clinic refuses, is blocked, refuses later encrypt and decshare
E3  sum check <= 0.5 s natively (in process), <= 2 s in the browser
"""
from __future__ import annotations

import argparse
import json
import os
import re

STRONG = [f"boost{b}{f}" for b in ("2", "3", "5", "10") for f in ("", "_flip")]
HONEST = re.compile(r"^(honest|dp[0-9.]+_honest)$")


def sim_stats(sim):
    rows = sim["rows"]
    u1 = {c: {k: v["check_reject"] for k, v in r.items() if HONEST.match(k)} for c, r in rows.items()}
    u2 = {c: {k: r[k]["check_reject"] for k in STRONG} for c, r in rows.items()}
    u3 = {c: {k: r[k]["harmful_missed_by_both"] for k in STRONG} for c, r in rows.items()}
    weak = {c: {k: {m: r[k][m] for m in ("check_reject", "holdout_reject", "harmful", "harmful_missed_by_both")}
                for k in r if k.startswith("boost1.")} for c, r in rows.items()}
    dpb = {c: {k: {m: r[k][m] for m in ("check_reject", "holdout_reject", "harmful_missed_by_both")}
               for k in r if k.startswith("dp") and "boost" in k} for c, r in rows.items()}
    honest_ratio = {c: max(r[k]["ratio_quad_max"] for k in r if k == "honest") for c, r in rows.items()}
    return {
        "U1": {"holds": all(v == 0 for r in u1.values() for v in r.values()), "per_cell": u1},
        "U2": {"holds": all(v >= 0.99 for r in u2.values() for v in r.values()),
               "min": min(v for r in u2.values() for v in r.values()), "per_cell": u2},
        "U3": {"holds": all(v <= 0.01 for r in u3.values() for v in r.values()),
               "max": max(v for r in u3.values() for v in r.values()), "per_cell": u3},
        "weak_boosts_reported": weak, "dp_boost_reported": dpb, "honest_ratio_quad_max": honest_ratio}


def e2e_stats(e2e):
    runs = e2e["native"] + e2e["browser"]
    e1, e2, e3 = [], [], []
    for r in runs:
        name = f"{'browser' if r['browser'] else 'native'}:{r['dataset']}:{r['seed']}:{r['clinics']}:{int(r['pq'])}"
        a = r["E1"]
        ok = a["steps_ok"] and a["rel_err_vs_plaintext_clinic1"] <= 1e-6 and a["sum_check_passed_everywhere"]
        dp = r.get("E1_dp")
        if dp is not None:
            ok = ok and dp["all_applied"] and dp["count_check_passed"] and all(s is not None for s in dp["sum_check"])
        e1.append({"run": name, "holds": bool(ok), "rel_err": a["rel_err_vs_plaintext_clinic1"],
                   "sum_check": a["sum_check"], "dp_sum_check": dp["sum_check"] if dp else None})
        b = r["E2"]
        ok = b["before_apply_ok"] and b["all_refused"] and b["all_blocked"] and b["later_refused"]
        # (amendment 2) the browser's blocked.json records quad and declared but no ratios
        scs = [d["blocked"]["sum_check"] for d in b["detail"] if d.get("blocked")]
        ratios = [s.get("ratio_quad", s["quad"] / s["declared"]) for s in scs]
        e2.append({"run": name, "holds": bool(ok), "ratio_quad_blocked": ratios,
                   **{k: b[k] for k in ("before_apply_ok", "all_refused", "all_blocked", "later_refused")}})
        if r["browser"]:
            ms = r.get("E3_browser_ms")
            e3.append({"run": name, "browser_ms": ms, "holds": ms is not None and ms <= 2000})
        else:
            s = r["E3_native"]["sum_check_s_max"]
            e3.append({"run": name, "native_s": s, "holds": s <= 0.5})
    return {"E1": {"holds": all(x["holds"] for x in e1), "rows": e1},
            "E2": {"holds": all(x["holds"] for x in e2), "rows": e2},
            "E3": {"holds": all(x["holds"] for x in e3), "rows": e3,
                   "native_s_max": max((x["native_s"] for x in e3 if "native_s" in x), default=None),
                   "browser_ms_max": max((x["browser_ms"] for x in e3 if x.get("browser_ms") is not None),
                                         default=None)},
            "runs": len(runs), "native_runs": len(e2e["native"]), "browser_runs": len(e2e["browser"])}


def size_stats(size):
    out = {}
    for c, r in size["rows"].items():
        out[c] = {"total": r["total"], "honest_false_alarm": r["cases"]["honest"]["reject"],
                  "honest_ratio_max": r["cases"]["honest"]["ratio_quad_max"],
                  **{k: r["cases"][k]["reject"] for k in r["cases"] if k != "honest"}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--e2e", required=True)
    ap.add_argument("--size")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"protocol": "sum_check_protocol.json + sum_check_protocol_amendment1.json"}
    res.update(sim_stats(json.load(open(a.sim))))
    res.update(e2e_stats(json.load(open(a.e2e))))
    if a.size and os.path.exists(a.size):
        res["size_reported"] = size_stats(json.load(open(a.size)))
    for k in ("U1", "U2", "U3", "E1", "E2", "E3"):
        print(k, "holds" if res[k]["holds"] else "DOES NOT HOLD")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
