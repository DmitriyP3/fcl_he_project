"""Statistics of attack_repeats_protocol: how often each attack works before its fix and after it.

Reads attack_repeats_<name>.json from --dir; for every hypothesis the number of runs with the stated outcome and the
exact (Clopper-Pearson) 95 % interval of its rate. Datasets and clinic numbers are fixed by the protocol.

    python scripts/attack_repeats_stats.py --out results/deep_prompts/attack_repeats_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

from scipy.stats import beta

SMALL = 1e-6


def interval(k, n):
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def rate(flags, planned):
    k, n = sum(map(bool, flags)), len(flags)
    return {"runs": n, "met": k, "rate_ci95": interval(k, n) if n else None, "planned": planned,
            "supported": bool(n == planned and k == n)}


def vals(d):
    return list(d.values()) if isinstance(d, dict) else list(d)


def forged_applied(r):
    q = r["R2"]
    return bool(q["applied_everywhere"] and max(vals(q["rel_err_vs_target"])) <= SMALL
                and min(vals(q["rel_err_vs_honest_sum"])) >= 0.1)


def refused_after(r):
    q = r["R2"]
    return bool(q["all_refused"] and all(x == 1 for x in vals(q["rounds_after"])))


def honest_ok(r):
    return bool(r["R1"]["steps_ok"] and max(vals(r["R1"]["rel_err_all_honest"])) <= SMALL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/deep_prompts")
    ap.add_argument("--n", type=int, default=30, help="planned native runs per attack")
    ap.add_argument("--n-web", type=int, default=10, help="planned browser runs per attack")
    ap.add_argument("--n-traffic", type=int, default=10, help="planned seeds of the recorded-traffic grid")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    def load(name):
        with open(os.path.join(a.dir, f"attack_repeats_{name}.json"), encoding="utf-8") as f:
            d = json.load(f)
        return d["runs"] if isinstance(d, dict) else d
    H, info = {}, {}
    ad_b, ad_a = load("adaptive_before"), load("adaptive_after")
    H["AR1 adaptive share, before: forged result applied by every honest clinic"] = rate(
        map_(forged_applied, ad_b), a.n)
    H["AR2 adaptive share, after: refused by every honest clinic, forger named"] = rate(
        map_(lambda r: r["R2"]["SF2a_met"] and r["R2"]["SF2b_met"], ad_a), a.n)
    rs_b, rs_a, rs_w = load("resign_before"), load("resign_after"), load("resign_browser")
    H["AR3 re-signed commitment, before: applied"] = rate(map_(forged_applied, rs_b), a.n)
    H["AR4 re-signed commitment, after: refused, forger named"] = rate(map_(refused_after, rs_a), a.n)
    H["AR4w the same with a browser clinic"] = rate(map_(refused_after, rs_w), a.n_web)
    cr_b, cr_a = load("crossset_before"), load("crossset_after")
    H["AR5 two decrypting sets, before: applied"] = rate(map_(lambda r: r["R2"]["SF2d_before_met"], cr_b), a.n)
    H["AR6 two decrypting sets, after: refused, allowed set named"] = rate(
        map_(lambda r: r["R2"]["SF2d_after_met"], cr_a), a.n)
    ks = load("keysub")
    H["AR7 planted key, before: the server alone reads the sum"] = rate(
        map_(lambda r: r["server_reads_sum_rel_err"] <= SMALL, ks), a.n)

    def key_ok(r):
        n = r["clinics"]
        g = (r["a_substituted_cpk"]["refused"] == n and r["b_substituted_share"]["refused_verified_before"] == n
             and r["b_substituted_share"]["refused_fresh"] == n and r["c_description"]["refused"] == n
             and r["d_no_record"]["refused"] == n)
        if r["pq"]:
            g = g and r["e_forged_ed25519"]["refused"] == r["e_forged_ed25519"]["clinics"] and all(
                x["server_refused"] and x["clinics_refused"] == n
                for k, x in r["f_update_mldsa"].items() if isinstance(x, dict))
        return g
    ka, kw = load("keys"), load("keys_browser")
    H["AR8 planted key and other key forgeries, after: refused by every clinic"] = rate(map_(key_ok, ka), a.n)
    H["AR8w the same at the browser clinic"] = rate(map_(lambda r: all(
        r["W2"][k]["refused"] and not r["W2"][k]["published"]
        for k in ("substituted_cpk_first", "substituted_cpk", "description", "outside_protocol")), kw), a.n_web)
    tr = load("traffic")
    cl, pq = [r for r in tr if not r["pq"]], [r for r in tr if r["pq"]]
    clt = [r for r in cl if r["t"] < r["N"]]
    H["AR9 recorded traffic, before: every total decrypted"] = rate(
        map_(lambda r: r["sum_attack"]["decrypted"] and r["sum_attack"]["rel_err"] <= SMALL, cl), 6 * a.n_traffic)
    H["AR9t recorded traffic, before, t < N: every clinic's update decrypted"] = rate(
        map_(lambda r: r["update_attack"]["key_rebuilt"] and max(r["update_attack"]["rel_err_per_clinic"]) <= SMALL,
             clt), 3 * a.n_traffic)
    H["AR10 recorded traffic, after: no total decrypted, no key rebuilt"] = rate(
        map_(lambda r: not r["sum_attack"]["decrypted"] and not (r.get("update_attack") or {}).get("key_rebuilt"),
             pq), 6 * a.n_traffic)
    H["AR10c control: with ML-KEM broken as well every total decrypted"] = rate(
        map_(lambda r: r["control_full_break"]["sum_attack"]["decrypted"], pq), 6 * a.n_traffic)
    gd, gw = load("guard"), load("guard_browser")
    for tag, runs, n in (("", gd, a.n), ("w", gw, a.n_web)):
        w = " (browser clinic)" if tag else ""
        H[f"AR11{tag} thin round postponed or no share issued{w}"] = rate(
            map_(lambda r: r["S1a"]["all_postponed"] and r["S1a"]["no_update_written"] and r["S1b"]["all_refused"],
                 runs), n)
        H[f"AR12{tag} false count found by every honest clinic{w}"] = rate(
            map_(lambda r: r["S2"]["all_detected"] and r["S2"]["all_blocked"] and r["S3"]["all_refused"], runs), n)
        H[f"AR13{tag} poisoned round rejected by every honest clinic{w}"] = rate(
            map_(lambda r: r["S4"]["steps_ok"] and r["S4"]["all_rejected"], runs), n)
    su = load("sum")
    H["AR14 doubled C with shifted labels refused by every honest clinic"] = rate(
        map_(lambda r: r["E2"]["before_apply_ok"] and r["E2"]["all_refused"] and r["E2"]["all_blocked"], su), a.n)
    # descriptive
    hon = ad_a + rs_a + cr_a
    H["AR15 honest round with the full tool: exact at every honest clinic"] = rate(map_(honest_ok, hon), 3 * a.n)
    ph = [c for r in gd + gw for c in r["S4"]["clinics"]]
    info["poison_clinics"] = {"rejected": sum(c["rejected"] for c in ph), "clinics": len(ph),
                              "acc_own_data": [min(c["test_acc_own_data"] for c in ph),
                                               max(c["test_acc_own_data"] for c in ph)],
                              "acc_if_kept": [min(r["S4"]["test_acc_if_poisoned_joint_kept"] for r in gd + gw),
                                              max(r["S4"]["test_acc_if_poisoned_joint_kept"] for r in gd + gw)]}
    kept = [bool(r["S0"]["holdout_kept_all"]) for r in gd + gw]
    info["honest_model_kept_by_all"] = {"runs": len(kept), "met": sum(kept),
                                        "rate_ci95": interval(sum(kept), len(kept))}
    fc = [bool(r["E1"]["sum_check_passed_everywhere"]) for r in su]
    info["honest_sum_check_passed"] = {"runs": len(fc), "met": sum(fc), "rate_ci95": interval(sum(fc), len(fc))}
    info["max_rel_err"] = {
        "honest": max(max(vals(r["R1"]["rel_err_all_honest"])) for r in hon),
        "planted_key_sum": max(r["server_reads_sum_rel_err"] for r in ks),
        "traffic_sum": max(r["sum_attack"]["rel_err"] for r in cl),
        "traffic_update": max(max(r["update_attack"]["rel_err_per_clinic"]) for r in clt),
        "forged_vs_target": max(max(vals(r["R2"]["rel_err_vs_target"])) for r in ad_b + rs_b + cr_b)}
    info["min_rel_distance_forged_vs_honest"] = min(min(vals(r["R2"]["rel_err_vs_honest_sum"]))
                                                    for r in ad_b + rs_b + cr_b)
    allr = ad_b + ad_a + rs_b + rs_a + rs_w + cr_b + cr_a + ks + ka + kw + gd + gw + su
    out = {"protocol": "results/deep_prompts/attack_repeats_protocol.json",
           "stats_written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "runs_started": [min(r["start"] for r in allr), max(r["start"] for r in allr)],
           "total_runs": len(allr) + len(tr), "datasets": dict(Counter(r["spec"].split(":")[0] for r in allr)),
           "hypotheses": H, "descriptive": info}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for k, v in H.items():
        print(f"{'OK ' if v['supported'] else 'NO '} {k}: {v['met']}/{v['runs']} {v['rate_ci95']}")
    print(json.dumps(info))


def map_(f, runs):
    return [bool(f(r)) for r in runs]


if __name__ == "__main__":
    main()
