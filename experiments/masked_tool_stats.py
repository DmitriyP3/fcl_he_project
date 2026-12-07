#!/usr/bin/env python3
"""Hypotheses H1-H5 of results/deep_prompts/masked_tool_protocol.json from the confirmation runs.

    python experiments/masked_tool_stats.py results/deep_prompts/masked_tool_runs_a.json \\
        results/deep_prompts/masked_tool_runs_b.json --out results/deep_prompts/masked_tool_stats.json
"""
from __future__ import annotations

import argparse
import json

RUNS = [("organamnist", 711, 3, False), ("organamnist", 712, 5, True), ("dermamnist", 713, 3, True),
        ("dermamnist", 714, 5, False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allr = {}
    for f in a.files:
        allr.update(json.load(open(f, encoding="utf-8")))
    runs = []
    for ds, seed, n, pq in RUNS:
        key = f"{ds}|n150_noniid|{seed}|{n}|{'pq' if pq else 'x25519'}"
        if key not in allr:
            raise SystemExit(f"missing run {key}")
        runs.append((key, allr[key]))
    h1 = {"max_rel_dev_W": 0.0, "max_abs_dev_b": 0.0, "min_agreement": 1.0, "all_identical": True,
          "classes_match": True, "empty_round_completed": True}
    for _, r in runs:
        for t in r["tasks"]:
            h1["max_rel_dev_W"] = max(h1["max_rel_dev_W"], t["max_rel_dev_W"])
            h1["max_abs_dev_b"] = max(h1["max_abs_dev_b"], t["max_abs_dev_b"])
            h1["min_agreement"] = min(h1["min_agreement"], t["prediction_agreement"])
            h1["all_identical"] &= t["clinics_identical"]
            h1["classes_match"] &= t["classes_match"]
        h1["empty_round_completed"] &= r["after_attacks"]["completed"]
        h1["max_rel_dev_W_empty_round_vs_task3"] = max(h1.get("max_rel_dev_W_empty_round_vs_task3", 0.0),
                                                       r["after_attacks"]["max_rel_dev_W_vs_task3"])
    h1["pass"] = (h1["max_rel_dev_W"] <= 1e-5 and h1["max_abs_dev_b"] <= 0.01 and h1["min_agreement"] >= 0.999
                  and h1["all_identical"] and h1["classes_match"] and h1["empty_round_completed"])
    h2 = {"z_substitution": sum(r["z_substitution"]["server_refused"] and not r["z_substitution"]["sz_published"]
                                for _, r in runs),
          "cancellation": sum(r["cancellation"]["clinics_refused"] == r["clinics"] for _, r in runs),
          "isolation": sum(r["isolation"]["clinic0_refused"] for _, r in runs),
          "negative_counts": sum(r["negative_counts"]["honest_clinics_refused"] == r["negative_counts"]
                                 ["honest_clinics"] for _, r in runs),
          "key_and_description": sum(r["key_substitution"]["clinics_refused"] == r["clinics"]
                                     and r["key_substitution"]["description_change_refused"] == r["clinics"]
                                     and r["key_substitution"]["updates_written"] == 0 for _, r in runs),
          "forged_ed25519": sum(r["forged_ed25519_box_key"]["ed25519_check_accepts"]
                                and r["forged_ed25519_box_key"]["refused"] for _, r in runs if r["pq"]),
          "runs": len(runs), "pq_runs": sum(r["pq"] for _, r in runs)}
    h2["pass"] = all(h2[k] == h2["runs"] for k in ("z_substitution", "cancellation", "isolation", "negative_counts",
                                                     "key_and_description")) and h2["forged_ed25519"] == h2["pq_runs"]
    ct = [r["clinic_tool_key_substitution"] for _, r in runs]
    h3 = {"max_rel_err_sum": max(c["server_reads_sum_rel_err"] for c in ct),
          "min_single_update_max_abs": min(c["single_update_max_abs"] for c in ct)}
    h3["pass"] = h3["max_rel_err_sum"] <= 1e-6 and h3["min_single_update_max_abs"] >= 1e6
    pc = [c for _, r in runs for c in r["poisoning"]["clinics"]]
    h4 = {"clinics": len(pc), "kept_local": sum(c["kept"] == "local" for c in pc),
          "min_kept_minus_local": min(c["eval_acc_kept"] - c["eval_acc_local"] for c in pc),
          "joint_acc_range": [min(c["eval_acc_joint"] for c in pc), max(c["eval_acc_joint"] for c in pc)],
          "local_acc_range": [min(c["eval_acc_local"] for c in pc), max(c["eval_acc_local"] for c in pc)],
          "before_round_acc_range": [min(c["eval_acc_before_round"] for c in pc),
                                     max(c["eval_acc_before_round"] for c in pc)]}
    h4["pass"] = h4["min_kept_minus_local"] >= -0.03 and all(r["poisoning"]["completed"] for _, r in runs)
    h5 = {"per_run": {}}
    ok = True
    for k, r in runs:
        w = max(t["wall_s"] for t in r["tasks"])
        u = max(t["update_MiB"] for t in r["tasks"])
        h5["per_run"][k] = {"max_task_round_s": w, "update_MiB": u, "rotation_keys_MiB": r["rotation_keys_MiB"],
                            "times_s": r["times_s"]}
        ok &= w <= (600 if r["clinics"] == 3 else 900) and u <= 25 and r["rotation_keys_MiB"] <= 300
    h5["pass"] = bool(ok)
    out = {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5,
           "poisoning_per_clinic": {k: r["poisoning"]["clinics"] for k, r in runs}}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    for h in ("H1", "H2", "H3", "H4", "H5"):
        print(h, "PASS" if out[h]["pass"] else "FAIL", {k: v for k, v in out[h].items() if k not in ("per_run",)})


if __name__ == "__main__":
    main()
