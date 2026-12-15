#!/usr/bin/env python3
"""Equal-data test of the hybrid (results/deep_prompts/equal_data_protocol.json).

The hybrid adds the one-shot sums of the validation images to the aggregate (its mixing weight is calibrated
on them), while prompts and LoRA in the earlier confirmations never trained on those images. Here prompts and
LoRA also train on training + validation images (deep_prompts.py --train-on-val, tags deep+tv and lora+tv),
and the hybrid built over the plain runs is compared with them, on new seeds, in three groups of settings:
    F  OrganCMNIST / OrganSMNIST (test images of the fourth confirmation, --test-set fresh4),
    V  CT planes as domains (--test-set views_fresh),
    S  blood cells of two hospitals as two tasks (--test-set sites_fresh).
Bootstrap and Holm come from experiments/confirm_stats.py (unchanged); the Holm correction runs over the twelve
primary comparisons of all groups together. A sign test over the (setting, seed) pairs is reported next to
the bootstrap, since 5-10 seeds estimate the spread between seeds poorly.

    python experiments/equal_data_stats.py --scores F=results/deep_prompts/scores_equal_F \
        V=results/deep_prompts/scores_equal_V S=results/deep_prompts/scores_equal_S --seeds 121-130 \
        --out results/deep_prompts/equal_data_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confirm_stats as CS  # noqa: E402

CRYPTO = {"deep": "threshold", "lora": "threshold", "deep+tv": "threshold", "lora+tv": "threshold"}

PRIMARY = {
    "E1 hybrid over prompts vs prompts trained on training + validation images":
        (("deep", "mix-r2"), ("deep+tv", "head")),
    "E2 hybrid over LoRA vs LoRA trained on training + validation images": (("lora", "mix-r2"), ("lora+tv", "head")),
    # the add-on with equal data: a fixed mixture (no validation images are left to choose weights) over the unit
    # trained on training + validation images, its LDA from the training + validation sums
    "E3 fixed mixture over prompts+tv vs prompts+tv": (("deep+tv", "fixmixtv"), ("deep+tv", "head")),
    "E4 fixed mixture over LoRA+tv vs LoRA+tv": (("lora+tv", "fixmixtv"), ("lora+tv", "head")),
}
SECONDARY = {
    "R1 hybrid over prompts vs prompts (replication of F1/V1/S1 on new seeds)": (("deep", "mix-r2"), ("deep", "head")),
    "R2 hybrid over LoRA vs LoRA (replication of F4/V2/S2 on new seeds)": (("lora", "mix-r2"), ("lora", "head")),
    "D1 prompts on training + validation vs prompts": (("deep+tv", "head"), ("deep", "head")),
    "D2 LoRA on training + validation vs LoRA": (("lora+tv", "head"), ("lora", "head")),
    "X1 hybrid over prompts vs LoRA trained on training + validation images": (("deep", "mix-r2"), ("lora+tv", "head")),
}


def add_fixed_mixture(runs):
    """test_fixmixtv: log_softmax(LDA from training + validation sums) + 0.5 (log_softmax(head) + log_softmax(LDA on
    the unit's features)), the validation-free mixture of the third confirmation (confirm_stats.py fixed-mix) with the
    sums of all labelled images; stored as scores so that confirm_stats.predictions takes its argmax."""
    for kinds in runs.values():
        for tag, seeds in kinds.items():
            if not tag.endswith("+tv"):
                continue
            for d in seeds.values():
                lt = {k: CS.H.log_softmax(d[f"test_{k}"].astype(np.float64)) for k in ("lda_trval", "head", "ldap")}
                d["test_fixmixtv"] = lt["lda_trval"] + 0.5 * (lt["head"] + lt["ldap"])


def sign_test(runs, pair) -> dict:
    """Two-sided exact sign test over the (setting, seed) differences of FAA (ties dropped)."""
    (ka, ma), (kb, mb) = pair
    d = []
    for kinds in runs.values():
        if ka not in kinds or kb not in kinds:
            continue
        for s in sorted(set(kinds[ka]) & set(kinds[kb])):
            a, b = kinds[ka][s], kinds[kb][s]
            fa = CS.H.faa(CS.predictions(a, ma), a)
            fb = CS.H.faa(CS.predictions(b, mb), b)
            d.append(fa - fb)
    d = np.asarray(d)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    n = pos + neg
    k = min(pos, neg)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"pairs": int(len(d)), "positive": pos, "negative": neg, "p": float(p)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, help="GROUP=folder of per-image scores")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--started", default="", help="start time of the runs (written into the result)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = CS.seeds_arg(args.seeds)
    res = {"protocol": "results/deep_prompts/equal_data_protocol.json", "seeds": args.seeds, "n_boot": args.n_boot,
           "runs_started": args.started, "stats_written": datetime.now().isoformat(timespec="seconds"),
           "groups": {}}
    allruns = {}
    for spec in args.scores:
        g, _, folder = spec.partition("=")
        runs = CS.load_runs(folder, seeds, CRYPTO)
        add_fixed_mixture(runs)
        allruns.update(runs)
        out = {"settings": sorted(runs),
               "seeds_per_setting": {k: {t: sorted(v) for t, v in kinds.items()} for k, kinds in sorted(runs.items())},
               "primary": CS.compare(runs, PRIMARY, args.n_boot, seed=0),
               "secondary": CS.compare(runs, SECONDARY, args.n_boot, seed=1)}
        for part, pairs in (("primary", PRIMARY), ("secondary", SECONDARY)):
            for k, v in out[part].items():
                v["sign_test"] = sign_test(runs, pairs[k])
        res["groups"][g] = out
    ps = {f"{g}: {k}": v["pooled"]["p"] for g, o in res["groups"].items() for k, v in o["primary"].items()}
    adj = CS.holm(ps)
    for g, o in res["groups"].items():
        for k, v in o["primary"].items():
            v["pooled"]["p_holm"] = adj[f"{g}: {k}"]
            v["pooled"]["supported"] = bool(v["pooled"]["diff_pp"] > 0 and adj[f"{g}: {k}"] < 0.05)
    res["all_groups"] = CS.compare(allruns, {**PRIMARY, **SECONDARY}, args.n_boot, seed=5)
    for k, v in res["all_groups"].items():
        v["sign_test"] = sign_test(allruns, {**PRIMARY, **SECONDARY}[k])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    for g, o in list(res["groups"].items()) + [("all", {"pooled over groups": res["all_groups"]})]:
        for part, d in o.items():
            if not isinstance(d, dict) or part in ("seeds_per_setting",):
                continue
            print(f"== {g} {part}")
            for k, v in d.items():
                p = v["pooled"]
                print(f"  {k}: {p['diff_pp']:+.2f} pp [{p['ci95_pp'][0]:+.2f}; {p['ci95_pp'][1]:+.2f}], p {p['p']:.4f}"
                      + (f", Holm {p['p_holm']:.4f}" if "p_holm" in p else "")
                      + f", settings won {p['settings_won']}/{p['settings']}, sign test "
                      f"{v['sign_test']['positive']}+/{v['sign_test']['negative']}- p {v['sign_test']['p']:.4f}")


if __name__ == "__main__":
    main()
