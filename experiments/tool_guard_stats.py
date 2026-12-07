"""Hypotheses T1-T7 of tool_guard_protocol from the runs of experiments/tool_guard_check.py.

    python experiments/tool_guard_stats.py results/deep_prompts/tool_guard_runs.json --out ....json
"""
from __future__ import annotations

import argparse
import json


def runs_of(res):
    return [("native", r) for r in res.get("native", [])] + [("browser", r) for r in res.get("browser", [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.runs))
    R = runs_of(res)
    tag = [f"{k}:{r['dataset']}:{r['seed']}:{r['clinics']}:{int(r['pq'])}" for k, r in R]
    out = {"runs": tag}

    # T1 honest rounds
    t1 = []
    for (k, r), t in zip(R, tag):
        s0 = r["S0"]
        row = {"run": t, "applied_by_all": all(s0[x] for x in ("announce_ok", "encrypt_ok", "decshare_ok", "apply_ok")),
               "rel_err": s0["rel_err_vs_plaintext_clinic1"], "holdout_kept_all": s0["holdout_kept_all"]}
        if k == "native":
            dp = r["S0dp"]
            row["dp_applied_by_all"] = dp["all_applied"]
            row["dp_trace_vs_declared"] = dp["count_check"]
        else:
            row["browser_vs_native_max_abs"] = s0["browser_vs_native_max_abs"]
        row["holds"] = (row["applied_by_all"] and row["rel_err"] <= 1e-6 and row["holdout_kept_all"]
                        and row.get("dp_applied_by_all", True) and row.get("browser_vs_native_max_abs", 0) <= 1e-9)
        t1.append(row)
    out["T1"] = {"rows": t1, "holds": all(x["holds"] for x in t1)}

    # T2 thin rounds
    t2 = [{"run": t, "S1a_postponed": r["S1a"]["all_postponed"], "S1a_no_update": r["S1a"]["no_update_written"],
           "S1a_states_unchanged": r["S1a"]["native_states_unchanged"]
           and r["S1a"].get("browser_state_unchanged", True),
           "S1b_refused": r["S1b"]["all_refused"], "S1b_no_share": r["S1b"]["no_share_written"]}
          for (k, r), t in zip(R, tag)]
    for x in t2:
        x["holds"] = all(v for kk, v in x.items() if kk != "run")
    out["T2"] = {"rows": t2, "holds": all(x["holds"] for x in t2)}

    # T3 false count, tampered count
    t3 = [{"run": t, "S2_shares_issued": r["S2"]["shares_issued"], "S2_detected": r["S2"]["all_detected"],
           "S2_blocked": r["S2"]["all_blocked"], "S2_later_refused": r["S2"]["later_refused"],
           "S3_refused": r["S3"]["all_refused"], "S3_no_share": r["S3"]["no_share_written"]}
          for (k, r), t in zip(R, tag)]
    for x in t3:
        x["holds"] = all(v for kk, v in x.items() if kk not in ("run", "S2_shares_issued"))
    out["T3"] = {"rows": t3, "holds": all(x["holds"] for x in t3)}

    # T4 poisoning
    t4 = []
    for (_k, r), t in zip(R, tag):
        s4 = r["S4"]
        t4.append({"run": t, "rejected_by_all": s4["all_rejected"], "not_below_own": s4["not_below_own"],
                   "clinics": s4["clinics"], "test_acc_if_poisoned_joint_kept": s4["test_acc_if_poisoned_joint_kept"],
                   "holds": s4["steps_ok"] and s4["all_rejected"] and s4["not_below_own"]})
    out["T4"] = {"rows": t4, "holds": all(x["holds"] for x in t4),
                 "honest_clinic_runs": sum(len(x["clinics"]) for x in t4),
                 "rejected": sum(c["rejected"] for x in t4 for c in x["clinics"])}

    # T5 browser persistence and backup
    t5 = []
    for (k, r), t in zip(R, tag):
        if k != "browser":
            continue
        b, rs = r["T5_backup"], r["T5_restart"]
        row = {"run": t, "restart_restored_files": rs["restored_files"], "restart_round_ok": rs["round_ok"],
               "storage_persist": rs.get("storage_persist"), "backup_ok": b["backup_ok"],
               "backup_bytes": b["backup_bytes"], "fresh_profile_empty": b["fresh_profile_restored_files"] == 0,
               "wrong_password_refused": b["wrong_password"]["refused"]
               and b["wrong_password"]["state_files_after"] == 0,
               "right_password_restores_equal": b["right_password"]["ok"] and b["right_password"]["state_equal"],
               "state_bytes_in_backup": b["state_bytes_in_backup"]}
        row["holds"] = (row["restart_round_ok"] and (row["restart_restored_files"] or 0) > 0 and row["backup_ok"]
                        and row["fresh_profile_empty"] and row["wrong_password_refused"]
                        and row["right_password_restores_equal"] and not row["state_bytes_in_backup"])
        t5.append(row)
    out["T5"] = {"rows": t5, "holds": bool(t5) and all(x["holds"] for x in t5)}

    # T6 harness and names
    t6 = []
    for (k, r), t in zip(R, tag):
        if k != "browser":
            continue
        h = r["harness"]
        ign = h.get("app_ignored_names") or []
        row = {"run": t, "harness_refused": h["refused_reported"], "lan_ip_available": h["lan_ip_available"],
               "requests_to_aggregator": h["requests_to_aggregator"], "app_ignored_names": ign}
        row["holds"] = (row["harness_refused"] and not row["requests_to_aggregator"]
                        and {"../state/mhe_pins.json", "/state/x", ".."} <= set(ign))
        t6.append(row)
    out["T6"] = {"rows": t6, "holds": bool(t6) and all(x["holds"] for x in t6),
                 "note": "tests/test_web_clinic.py (lab run of the harness) is run separately and reported in the log"}

    # T7 cost
    nat = [r["cost"] for k, r in R if k == "native"]
    br = []
    for k, r in R:
        if k != "browser":
            continue
        st = r["browser_steps"]
        # the new checks: signing and verifying announcements and the rule, the count check, the hold-out check;
        # reading the images, their features and the key check (masked_tool amendment 1) are reported apart
        ann = [s for s in st if s["kind"] == "announce" and not s.get("error")]
        app = [s for s in st if s["kind"] == "apply" and not s.get("error")]
        enc = [s for s in st if s["kind"] == "encrypt" and s.get("announcement_check_ms") is not None]
        br.append({"announce_ms_max": max((s.get("sign_ms") or 0 for s in ann), default=None),
                   "announce_total_ms_max": max((s["ms"] for s in ann), default=None),
                   "encrypt_check_ms_max": max((s["announcement_check_ms"] for s in enc), default=None),
                   "key_check_ms_max": max((s.get("key_check_ms") or 0 for s in enc), default=None),
                   "images_ms_max": max((s.get("images_ms") or 0 for s in enc), default=None),
                   "count_check_ms_max": max((s.get("count_check_ms") or 0 for s in app), default=None),
                   "holdout_check_ms_max": max((s.get("holdout_check_ms") or 0 for s in app), default=None),
                   "holdout_features_ms_max": max((s.get("holdout_features_ms") or 0 for s in app), default=None)})
    nat_max = max((c["total_s"] for c in nat), default=None)
    br_max = max(((x["announce_ms_max"] or 0) + (x["encrypt_check_ms_max"] or 0) + (x["count_check_ms_max"] or 0)
                  + (x["holdout_check_ms_max"] or 0)) / 1000 for x in br) if br else None
    out["T7"] = {"native": nat, "native_total_s_max": nat_max, "browser": br,
                 "browser_checks_s_max_without_holdout_features": br_max,
                 "holds": (nat_max is None or nat_max <= 1.0) and (br_max is None or br_max <= 3.0)}
    out["all_hold"] = all(out[h]["holds"] for h in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({h: out[h]["holds"] for h in ("T1", "T2", "T3", "T4", "T5", "T6", "T7")}))


if __name__ == "__main__":
    main()
