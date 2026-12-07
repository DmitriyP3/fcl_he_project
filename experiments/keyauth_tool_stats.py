#!/usr/bin/env python3
"""Hypotheses K1-K3 and W1-W4 of results/deep_prompts/masked_tool_protocol_amendment1.json from the confirmation runs
of experiments/keyauth_tool_check.py.

    python experiments/keyauth_tool_stats.py results/deep_prompts/keyauth_tool_runs.json \\
        --out results/deep_prompts/keyauth_tool_stats.json
"""
from __future__ import annotations

import argparse
import json

NATIVE = ["organcmnist:721:3:0", "organcmnist:722:5:1", "tissuemnist:723:3:1", "tissuemnist:724:5:0"]
BROWSER = ["organcmnist:731:3:0", "organcmnist:732:5:1", "tissuemnist:733:3:1", "tissuemnist:734:5:0"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allr = {}
    for f in a.files:
        allr.update(json.load(open(f, encoding="utf-8")))
    nat = [allr[f"native|{k}"] for k in NATIVE]
    web = [allr[f"browser|{k}"] for k in BROWSER]
    H = {}
    H["K1"] = {"max_rel_err": max(r["honest"]["max_rel_err"] for r in nat),
               "identical": sum(r["honest"]["clinics_identical"] for r in nat), "runs": len(nat)}
    H["K1"]["pass"] = H["K1"]["max_rel_err"] <= 1e-6 and H["K1"]["identical"] == len(nat)
    k2 = {"a": sum(r["a_substituted_cpk"]["refused"] == r["clinics"] and r["a_substituted_cpk"]["updates_written"] == 0
                   for r in nat),
          "b": sum(r["b_substituted_share"]["refused_verified_before"] == r["clinics"]
                   and r["b_substituted_share"]["refused_fresh"] == r["clinics"]
                   and r["b_substituted_share"]["updates_written"] == 0 for r in nat),
          "c": sum(r["c_description"]["refused"] == r["clinics"] and r["c_description"]["updates_written"] == 0
                   for r in nat),
          "d": sum(r["d_no_record"]["refused"] == r["clinics"] and r["d_no_record"]["updates_written"] == 0
                   for r in nat),
          "e": sum(r["e_forged_ed25519"]["ed25519_accepts"]
                   and r["e_forged_ed25519"]["refused"] == r["e_forged_ed25519"]["clinics"]
                   and r["e_forged_ed25519"]["updates_written"] == 0 for r in nat if r["pq"]),
          "f": sum(all(r["f_update_mldsa"][t]["server_refused"] and r["f_update_mldsa"][t]["clinics_refused"]
                       == r["clinics"] for t in ("missing", "wrong")) and r["f_update_mldsa"]["shares_written"] == 0
                   for r in nat if r["pq"]),
          "runs": len(nat), "pq_runs": sum(r["pq"] for r in nat)}
    k2["pass"] = all(k2[x] == k2["runs"] for x in "abcd") and all(k2[x] == k2["pq_runs"] for x in "ef")
    H["K2"] = k2
    H["K3"] = {"key_check_first_s_max": max(r["key_check_first_s"] for r in nat),
               "key_check_later_s_max": max(r["key_check_later_s"] for r in nat),
               "mldsa_sign_s_max": max(r["mldsa_sign_s"] for r in nat if r["pq"]),
               "update_extra_bytes_max": max(r["mldsa_meta_bytes"] for r in nat),
               "update_bytes": {f"{r['dataset']}|{r['clinics']}|{int(r['pq'])}": r["update_bytes"] for r in nat}}
    H["K3"]["pass"] = (H["K3"]["key_check_first_s_max"] <= 10 and H["K3"]["key_check_later_s_max"] <= 2
                       and H["K3"]["mldsa_sign_s_max"] <= 1 and H["K3"]["update_extra_bytes_max"] <= 10 * 1024)
    H["W1"] = {"max_rel_err": max(r["browser_decrypt_rel_err"] for r in web),
               "max_browser_vs_native": max(r["browser_vs_native_rel"] for r in web), "runs": len(web)}
    H["W1"]["pass"] = H["W1"]["max_rel_err"] <= 1e-6 and H["W1"]["max_browser_vs_native"] <= 1e-6
    w2 = {k: sum(r["W2"][k]["refused"] and not r["W2"][k]["published"] for r in web)
          for k in ("substituted_cpk_first", "substituted_cpk", "description", "outside_protocol")}
    w2["forged_ed25519"] = sum(r["W2_forged_ed25519"]["refused"] and not r["W2_forged_ed25519"]["published"]
                               for r in web if r["pq"])
    w2["runs"], w2["pq_runs"] = len(web), sum(r["pq"] for r in web)
    w2["traversal_names_ignored_all"] = all(len(r["W2"]["traversal_names_ignored"]) == 3 for r in web)
    w2["pass"] = (all(w2[k] == len(web) for k in ("substituted_cpk_first", "substituted_cpk", "description",
                                                   "outside_protocol")) and w2["forged_ed25519"] == w2["pq_runs"])
    H["W2"] = w2
    H["W3"] = {"runs_with_leak": [f"{r['dataset']}|{r['seed']}" for r in web if any(r["leak_found"].values())],
               "control_found": sum(r["control_found"] for r in web),
               "aggregator_served_code": sum(r["aggregator_served_code"] for r in web)}
    H["W3"]["pass"] = (not H["W3"]["runs_with_leak"] and H["W3"]["control_found"] == len(web)
                       and H["W3"]["aggregator_served_code"] == 0)
    H["W4"] = {"round_s_max": max(r["round_browser_s"] for r in web),
               "key_check_s_max": max(r["encrypt"]["check_ms"] for r in web) / 1000,
               "download_mb_max": max(r["download_mb"] for r in web),
               "features_s_max": max(r["encrypt"]["features_ms"] for r in web) / 1000,
               "crypto_encrypt_s_max": max(r["encrypt"]["crypto_ms"] for r in web) / 1000}
    H["W4"]["pass"] = (H["W4"]["round_s_max"] <= 120 and H["W4"]["key_check_s_max"] <= 15
                       and H["W4"]["download_mb_max"] <= 150)
    json.dump(H, open(a.out, "w", encoding="utf-8"), indent=1)
    for k, v in H.items():
        print(k, "PASS" if v["pass"] else "FAIL", {x: y for x, y in v.items() if x != "pass"})


if __name__ == "__main__":
    main()
