#!/usr/bin/env python3
"""Paired comparisons of the new-patient scenario with uncertainty from both the training seeds and
the test images, from the per-image scores of experiments/deep_prompts.py --dump.

The confidence intervals of the paper so far came from the spread over seeds only, while every seed
used the same test images; a gain smaller than the sampling error of the test set could then look
certain. Here every bootstrap replicate draws
  - the seeds of every setting with replacement, and
  - a weight for every test image (Poisson(1), the same weight for the image in every clinic, task,
    seed and method, since all of them are evaluated on the same test images),
and recomputes FAA (accuracy per clinic and task, averaged) for both methods. The settings are a fixed
design and are not resampled. The pooled difference is the mean over settings of the mean over seeds.
p-values are two-sided bootstrap p-values; the Holm correction runs over the primary comparisons.

    python experiments/confirm_stats.py --scores results/deep_prompts/scores_confirm2 --seeds 31-40 \
        --out results/deep_prompts/confirm2_stats.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid_rules as H  # noqa: E402

M2_VARIANTS = ("ridge", "lda", "ridge_tuned", "lda_tuned", "ridge_trval", "lda_trval")


def seeds_arg(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def load_runs(scores: str, seeds: list[int], crypto: str):
    """{setting: {kind: {seed: npz}}} for the runs of every kind with exchange."""
    runs = defaultdict(lambda: defaultdict(dict))
    rx = re.compile(r"^(?P<setup>.+?)_stream_(?P<tag>[a-z0-9+]+)_fed_lr_[0-9.e-]+_"
                    r"(?P<crypto>\w+?)_seed_(?P<seed>\d+)\.npz$")
    for f in sorted(glob.glob(os.path.join(scores, "*.npz"))):
        m = rx.match(os.path.basename(f))
        if not m or int(m["seed"]) not in seeds or m["crypto"] != crypto.get(m["tag"]):
            continue
        runs[m["setup"]][m["tag"]][int(m["seed"])] = dict(np.load(f))
    return runs


def predictions(d: dict, name: str) -> np.ndarray:
    if name in ("mix-r2", "mix-r", "gate"):
        return H.predict(d, name)
    if name == "fixed-mix":
        # amendment 6 of confirm3: the add-on without validation images - a fixed log-linear mixture of LDA from the
        # one-shot sums and the iterative unit (its head and LDA on its features), native scales, no choice at all
        lt = {k: H.log_softmax(d[f"test_{k}"].astype(np.float64)) for k in ("lda", "head", "ldap")}
        return (lt["lda"] + 0.5 * (lt["head"] + lt["ldap"])).argmax(1)
    return d[f"test_{name}"].argmax(1)


def weighted_faa(ok: np.ndarray, seg: np.ndarray, w: np.ndarray) -> float:
    """FAA with image weights: weighted accuracy per (clinic, task) segment, averaged over segments."""
    num = np.bincount(seg, weights=ok * w)
    den = np.bincount(seg, weights=w)
    keep = den > 0
    return float(np.mean(num[keep] / den[keep]))


def compare(runs, pairs, n_boot=2000, seed=0):
    """pairs: {label: ((kind_a, method_a), (kind_b, method_b))}, method_b may be "m2-best" (the variant of
    method 2 with the highest mean test FAA in the setting: a choice in hindsight that favours method 2).
    Returns {label: {...}} with per-setting and pooled results."""
    rng = np.random.default_rng(seed)
    out = {}
    for label, ((ka, ma), (kb, mb)) in pairs.items():
        per = {}
        for setting, kinds in sorted(runs.items()):
            if ka not in kinds or kb not in kinds:
                continue
            sd = sorted(set(kinds[ka]) & set(kinds[kb]))
            if not sd:
                continue
            mb_s = mb
            if any(m not in H.RULES and f"test_{m}" not in kinds[k][sd[0]] for k, m in ((ka, ma), (kb, mb))
                   if m not in ("m2-best", "fixed-mix")):
                continue                          # the classifier was not stored in these runs
            if mb == "m2-best":
                avail = [v for v in M2_VARIANTS if f"test_{v}" in kinds[kb][sd[0]]]
                if not avail:
                    continue                      # the variants of method 2 were not stored in these runs
                mb_s = max(avail, key=lambda v: np.mean([H.faa(predictions(kinds[kb][s], v), kinds[kb][s])
                                                          for s in sd]))
            rows = []
            for s in sd:
                da, db = kinds[ka][s], kinds[kb][s]
                if not np.array_equal(da["test_row"], db["test_row"]):
                    raise SystemExit(f"{setting} seed {s}: different test images in the two runs")
                seg = (da["test_clinic"].astype(int) * 100 + da["test_task"].astype(int))
                _, seg = np.unique(seg, return_inverse=True)
                rows.append((predictions(da, ma) == da["test_y"], predictions(db, mb_s) == db["test_y"],
                             seg, da["test_row"].astype(int)))
            n_img = 1 + max(int(r[3].max()) for r in rows)
            ones = np.ones(n_img)
            diff = [weighted_faa(a, g, ones[r]) - weighted_faa(b, g, ones[r]) for a, b, g, r in rows]
            per[setting] = {"seeds": sd, "reference": mb_s, "diff": float(np.mean(diff)),
                            "wins": int(sum(x > 0 for x in diff)), "rows": rows, "n_img": n_img}
        if not per:
            continue
        boot = np.empty((n_boot, len(per)))
        n_ds = {}                                 # the sizes of one dataset share its test images
        for setting, p in per.items():
            n_ds[setting.split("_")[0]] = max(n_ds.get(setting.split("_")[0], 0), p["n_img"])
        for b in range(n_boot):
            w_ds = {k: rng.poisson(1.0, n).astype(np.float64) for k, n in sorted(n_ds.items())}
            for j, (setting, p) in enumerate(per.items()):
                w = w_ds[setting.split("_")[0]]
                pick = rng.integers(0, len(p["rows"]), len(p["rows"]))
                boot[b, j] = np.mean([weighted_faa(p["rows"][i][0], p["rows"][i][2], w[p["rows"][i][3]])
                                      - weighted_faa(p["rows"][i][1], p["rows"][i][2], w[p["rows"][i][3]])
                                      for i in pick])
        pooled = boot.mean(1)
        point = float(np.mean([p["diff"] for p in per.values()]))
        res = {"pooled": {"diff_pp": 100 * point,
                          "ci95_pp": [100 * float(np.percentile(pooled, 2.5)),
                                      100 * float(np.percentile(pooled, 97.5))],
                          "p": float(min(1.0, 2 * min((pooled <= 0).mean(), (pooled >= 0).mean()))),
                          "settings_won": int(sum(p["diff"] > 0 for p in per.values())), "settings": len(per)},
               "per_setting": {}}
        for j, (setting, p) in enumerate(per.items()):
            res["per_setting"][setting] = {
                "diff_pp": 100 * p["diff"], "seeds_won": p["wins"], "seeds": len(p["seeds"]),
                "reference": p["reference"],
                "ci95_pp": [100 * float(np.percentile(boot[:, j], 2.5)), 100 * float(np.percentile(boot[:, j], 97.5))]}
        out[label] = res
    return out


def holm(ps: dict) -> dict:
    """Holm-adjusted p-values."""
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        adj[k] = run
    return adj


PRIMARY = {
    "H1 hybrid vs LoRA": (("deep", "mix-r2"), ("lora", "head")),
    "H2 hybrid vs best method 2 (hindsight)": (("deep", "mix-r2"), ("deep", "m2-best")),
    "H3 hybrid vs whole network": (("deep", "mix-r2"), ("full", "head")),
    "H4 hybrid over LoRA vs LoRA": (("lora", "mix-r2"), ("lora", "head")),
}
POSTHOC = {    # added after the results, in answer to a review: not part of the protocol
    "hybrid vs LoRA trained on training + validation images": (("deep", "mix-r2"), ("lora+tv", "head")),
    "LoRA on training + validation images vs LoRA": (("lora+tv", "head"), ("lora", "head")),
    "hybrid over LoRA vs LoRA trained on training + validation images": (("lora", "mix-r2"), ("lora+tv", "head")),
}
# third confirmation on datasets never used in this scenario (results/deep_prompts/confirm3_protocol.json):
# the one-shot exchange with the frozen mixing rule as an add-on to an iterative encrypted exchange
PRIMARY3 = {
    "A1 hybrid over LoRA vs LoRA": (("lora", "mix-r2"), ("lora", "head")),
    "A2 hybrid over prompts vs prompts (method 1 head)": (("deep", "mix-r2"), ("deep", "head")),
    "A3 hybrid over LoRA vs best method 2 (hindsight)": (("lora", "mix-r2"), ("lora", "m2-best")),
}
SECONDARY3 = {
    "hybrid over the whole network vs the whole network": (("full", "mix-r2"), ("full", "head")),
    "hybrid over prompts vs LoRA": (("deep", "mix-r2"), ("lora", "head")),
    "hybrid over LoRA vs hybrid over prompts": (("lora", "mix-r2"), ("deep", "mix-r2")),
    "hybrid over prompts vs best method 2 (hindsight)": (("deep", "mix-r2"), ("deep", "m2-best")),
    "hybrid over LoRA vs LDA": (("lora", "mix-r2"), ("lora", "lda")),
    # amendment 1: fewer rounds with the add-on (prompts with 3 and 15 rounds per task, plaintext, seeds 41-45)
    "R1 hybrid over prompts, 3 rounds vs prompts alone, 15 rounds": (("deep+r3", "mix-r2"), ("deep+r15", "head")),
    "R2 hybrid over prompts, 3 rounds vs 5 rounds": (("deep+r3", "mix-r2"), ("deep", "mix-r2")),
    "R3 prompts alone, 3 rounds vs 15 rounds": (("deep+r3", "head"), ("deep+r15", "head")),
    # amendment 2: LoRA with 3 rounds (plaintext, seeds 41-45)
    "R4 hybrid over prompts, 3 rounds vs LoRA, 5 rounds": (("deep+r3", "mix-r2"), ("lora", "head")),
    "R5 hybrid over LoRA, 3 rounds vs LoRA, 5 rounds": (("lora+r3", "mix-r2"), ("lora", "head")),
    # amendment 4: prompts with 1 round (plaintext, seeds 41-45)
    "R6 hybrid over prompts, 1 round vs prompts alone, 15 rounds": (("deep+r1", "mix-r2"), ("deep+r15", "head")),
    "R7 hybrid over prompts, 1 round vs prompts alone, 5 rounds": (("deep+r1", "mix-r2"), ("deep", "head")),
}
# results/deep_prompts/confirm_tt1_protocol.json: the iterative exchange only in the first task
PRIMARY_TT = {
    "T1 hybrid, prompts trained in task 1 only vs the hybrid trained in every task (non-inferiority 1 pp)":
        (("deep+tt1", "mix-r2"), ("deep", "mix-r2")),
    "T2 hybrid, prompts trained in task 1 only vs prompts alone trained in every task":
        (("deep+tt1", "mix-r2"), ("deep", "head")),
    "T3 hybrid, prompts trained in task 1 only vs LoRA trained in every task":
        (("deep+tt1", "mix-r2"), ("lora", "head")),
}
SECONDARY_TT = {
    "prompts alone trained in task 1 only vs prompts alone trained in every task":
        (("deep+tt1", "head"), ("deep", "head")),
    "hybrid, prompts trained in task 1 only vs LDA (method 2)": (("deep+tt1", "mix-r2"), ("deep", "lda")),
}
# results/deep_prompts/confirm_views_protocol.json: CT planes (domain-incremental), the add-on under a shift
PRIMARY_V = {
    "V1 hybrid over prompts vs prompts alone": (("deep", "mix-r2"), ("deep", "head")),
    "V2 hybrid over LoRA vs LoRA": (("lora", "mix-r2"), ("lora", "head")),
    "V3 hybrid over prompts vs best method 2 (hindsight)": (("deep", "mix-r2"), ("deep", "m2-best")),
}
SECONDARY_V = {
    "hybrid over LoRA vs best method 2 (hindsight)": (("lora", "mix-r2"), ("lora", "m2-best")),
    "hybrid over prompts vs LoRA": (("deep", "mix-r2"), ("lora", "head")),
    "hybrid over LoRA vs hybrid over prompts": (("lora", "mix-r2"), ("deep", "mix-r2")),
    "hybrid over prompts vs LDA": (("deep", "mix-r2"), ("deep", "lda")),
    "fixed mixture over prompts vs prompts": (("deep", "fixed-mix"), ("deep", "head")),
    "fixed mixture over LoRA vs LoRA": (("lora", "fixed-mix"), ("lora", "head")),
    "method 2 (LDA) vs prompts alone": (("deep", "lda"), ("deep", "head")),
    "method 2 (LDA) vs LoRA": (("lora", "lda"), ("lora", "head")),
    # added 01.12 for the shift between institutions (before its runs): the iterative unit with a head against
    # forgetting - LDA from statistics of its own features accumulated over the tasks (as SLCA / RanPAC heads)
    "hybrid over prompts vs prompts with a statistics (LDA) head": (("deep", "mix-r2"), ("deep", "ldap")),
    "hybrid over LoRA vs LoRA with a statistics (LDA) head": (("lora", "mix-r2"), ("lora", "ldap")),
}
# results/deep_prompts/confirm4_protocol.json: fourth confirmation (OrganCMNIST, OrganSMNIST as new-patient datasets)
PRIMARY_F4 = {
    "F1 hybrid over prompts vs prompts alone": (("deep", "mix-r2"), ("deep", "head")),
    "F2 hybrid over prompts, 3 rounds vs prompts alone, 15 rounds": (("deep+r3", "mix-r2"), ("deep+r15", "head")),
    "F3 hybrid over prompts vs best method 2 (hindsight)": (("deep", "mix-r2"), ("deep", "m2-best")),
    "F4 hybrid over LoRA vs LoRA": (("lora", "mix-r2"), ("lora", "head")),
    "F5 hybrid over prompts vs the whole network, 15 rounds": (("deep", "mix-r2"), ("full+r15", "head")),
}
SECONDARY_F4 = {
    "hybrid, 3 rounds vs the hybrid, 15 rounds (non-inferiority 1 pp)": (("deep+r3", "mix-r2"), ("deep+r15", "mix-r2")),
    "hybrid, 3 rounds vs the hybrid, 5 rounds": (("deep+r3", "mix-r2"), ("deep", "mix-r2")),
    "fixed mixture over prompts vs prompts alone": (("deep", "fixed-mix"), ("deep", "head")),
    "fixed mixture over prompts, 3 rounds vs prompts alone, 15 rounds": (("deep+r3", "fixed-mix"),
                                                                         ("deep+r15", "head")),
    "hybrid over prompts vs LoRA": (("deep", "mix-r2"), ("lora", "head")),
    "hybrid over prompts vs LDA": (("deep", "mix-r2"), ("deep", "lda")),
    "hybrid over LoRA vs the whole network, 15 rounds": (("lora", "mix-r2"), ("full+r15", "head")),
    "hybrid over prompts vs prompts with a statistics (LDA) head": (("deep", "mix-r2"), ("deep", "ldap")),
    "hybrid over LoRA vs LoRA with a statistics (LDA) head": (("lora", "mix-r2"), ("lora", "ldap")),
}
# amendment 6 of confirm3: the add-on without validation images (own Holm family N1-N3)
NOVAL3 = {
    "N1 fixed mixture over LoRA vs LoRA": (("lora", "fixed-mix"), ("lora", "head")),
    "N2 fixed mixture over prompts vs LoRA": (("deep", "fixed-mix"), ("lora", "head")),
    "N3 fixed mixture over prompts vs prompts": (("deep", "fixed-mix"), ("deep", "head")),
    "fixed mixture over the whole network vs the whole network": (("full", "fixed-mix"), ("full", "head")),
}
# post hoc, outside the protocols (01.12.2026, after the results of R1): R1 without validation images - the hybrid
# calibrates and mixes on the clinics' validation images, the prompts alone do not use them; the fixed mixture of
# amendment 6 uses no validation images at all
POSTHOC3 = {
    "R1 without validation: fixed mixture over prompts, 3 rounds vs prompts alone, 15 rounds":
        (("deep+r3", "fixed-mix"), ("deep+r15", "head")),
    "fixed mixture over prompts, 3 rounds vs LoRA, 5 rounds": (("deep+r3", "fixed-mix"), ("lora", "head")),
    # after the review of 01.12: does the hybrid need more than three rounds? (both plaintext)
    "hybrid over prompts, 3 rounds vs the hybrid, 15 rounds": (("deep+r3", "mix-r2"), ("deep+r15", "mix-r2")),
}
SECONDARY = {
    "hybrid vs LDA": (("deep", "mix-r2"), ("deep", "lda")),
    "hybrid vs ridge with lambda by validation": (("deep", "mix-r2"), ("deep", "ridge_tuned")),
    "hybrid vs LDA with shrinkage by validation": (("deep", "mix-r2"), ("deep", "lda_tuned")),
    "hybrid vs LDA on training + validation images": (("deep", "mix-r2"), ("deep", "lda_trval")),
    "hybrid vs method 1 head": (("deep", "mix-r2"), ("deep", "head")),
    "hybrid over LoRA vs hybrid over prompts": (("lora", "mix-r2"), ("deep", "mix-r2")),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--seeds", required=True, help="e.g. 31-40")
    ap.add_argument("--crypto", default="deep=threshold,lora=threshold,full=plaintext,lora+tv=threshold")
    ap.add_argument("--exclude", nargs="*", default=[], help="settings to leave out (regex)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hypotheses", choices=["confirm2", "confirm3", "tt1", "views", "fresh4"], default="confirm2",
                    help="confirm3: the add-on hypotheses of the third confirmation (PRIMARY3, SECONDARY3)")
    args = ap.parse_args()
    global PRIMARY, SECONDARY, POSTHOC
    if args.hypotheses == "confirm3":
        PRIMARY, SECONDARY, POSTHOC = PRIMARY3, SECONDARY3, POSTHOC3
    elif args.hypotheses == "views":          # also the shift between institutions (confirm_sites_protocol.json)
        PRIMARY, SECONDARY, POSTHOC = PRIMARY_V, SECONDARY_V, {}
    elif args.hypotheses == "fresh4":
        PRIMARY, SECONDARY, POSTHOC = PRIMARY_F4, SECONDARY_F4, {}
    elif args.hypotheses == "tt1":
        PRIMARY, SECONDARY, POSTHOC = PRIMARY_TT, SECONDARY_TT, {}
    crypto = dict(x.split("=") for x in args.crypto.split(","))
    runs = load_runs(args.scores, seeds_arg(args.seeds), crypto)
    for rx in args.exclude:
        runs = {k: v for k, v in runs.items() if not re.search(rx, k)}
    res = {"seeds": args.seeds, "n_boot": args.n_boot, "settings": sorted(runs),
           "primary": compare(runs, PRIMARY, args.n_boot), "secondary": compare(runs, SECONDARY, args.n_boot, seed=1),
           "posthoc": compare(runs, POSTHOC, args.n_boot, seed=3),
           "bootstrap": "seeds resampled per setting; one Poisson(1) weight per test image shared by the sizes of a "
                        "dataset (they use the same test images)"}
    for size in ("n1000", "n400", "n150_noniid"):
        sub = {k: v for k, v in runs.items() if k.endswith("_" + size)}
        if sub:
            res[f"by_size_{size}"] = compare(sub, PRIMARY, args.n_boot, seed=2)
    if args.hypotheses == "confirm3":
        res["no_validation"] = compare(runs, NOVAL3, args.n_boot, seed=4)
        adj_n = holm({k: v["pooled"]["p"] for k, v in res["no_validation"].items() if k[:2] in ("N1", "N2", "N3")})
        for k, v in res["no_validation"].items():
            if k in adj_n:
                v["pooled"]["p_holm"] = adj_n[k]
    adj = holm({k: v["pooled"]["p"] for k, v in res["primary"].items()})
    for k, v in res["primary"].items():
        v["pooled"]["p_holm"] = adj[k]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    for part in ("primary", "secondary", "posthoc", "no_validation"):
        if part not in res:
            continue
        print(f"== {part}")
        for k, v in res[part].items():
            p = v["pooled"]
            print(f"  {k}: {p['diff_pp']:+.2f} pp [{p['ci95_pp'][0]:+.2f}; {p['ci95_pp'][1]:+.2f}], "
                  f"p {p['p']:.4f}" + (f", Holm {p['p_holm']:.4f}" if "p_holm" in p else "")
                  + f", settings won {p['settings_won']}/{p['settings']}")


if __name__ == "__main__":
    main()
