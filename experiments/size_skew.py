#!/usr/bin/env python3
"""Clinic size and class skew, separated: where does the gain of the fixed mixture over the trained model come from?

    python experiments/size_skew.py run [arguments of deep_prompts.py]
        deep_prompts.py with the additional splits n150 (150 images per clinic, the same class mix in every clinic)
        and n400_noniid (400 images, skewed class mix) of the datasets of this test and of its pilot.
    python experiments/size_skew.py stats --scores DIR --seeds 181-188 --started TIME --out FILE
        gain = accuracy of the fixed mixture minus accuracy of the trained model, for every size and class mix;
        paired bootstrap over seeds and test images, Holm over the primary tests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EXTRA = {"n150": (150, None), "n400_noniid": (400, 0.3), "n400": (400, None)}   # n400: missing for the hospitals
DATASETS = ("organc", "organs", "bloodsites", "bloodsitesrev", "organ", "blood")
SETS = DATASETS[:4]
CELLS = {"150 even": "n150", "150 skewed": "n150_noniid", "400 even": "n400", "400 skewed": "n400_noniid",
         "1000 even": "n1000"}
UNITS = {"prompts": "deep+tv", "LoRA": "lora+tv"}
CONTRASTS = {"size_at_even_mix": ("150 even", "1000 even"), "skew_at_150": ("150 skewed", "150 even"),
             "skew_at_400": ("400 skewed", "400 even"), "size_at_skewed_mix": ("150 skewed", "400 skewed")}
PRIMARY = ("gain 150 even", "gain 400 even", "size_at_even_mix", "skew_at_150")


def register():
    import deep_prompts as DP
    for d in DATASETS:
        for size, (n, alpha) in EXTRA.items():
            DP.SETUPS.setdefault(f"{d}_{size}", {**DP.SETUPS[f"{d}_n1000"], "n": n, "alpha": alpha})
    return DP


def scores(d):
    """Correctness of the trained model, the sums alone and the fixed mixture; all saw the same labelled images."""
    import confirm_stats as CS
    y = d["test_y"]
    lt = {k: CS.H.log_softmax(d[f"test_{k}"].astype(np.float64)) for k in ("lda_trval", "head", "ldap")}
    return {"network": lt["head"].argmax(1) == y, "sums": lt["lda_trval"].argmax(1) == y,
            "mixture": (lt["lda_trval"] + 0.5 * (lt["head"] + lt["ldap"])).argmax(1) == y}


def dataset(s: str) -> str:
    """The two orders of the blood hospitals are tested on the same images: they share the image weights."""
    return "blood" if s.startswith("bloodsites") else s


def stats(args):
    import confirm_stats as CS
    seeds = CS.seeds_arg(args.seeds)
    runs = CS.load_runs(args.scores, seeds, {t: "threshold" for t in UNITS.values()})
    cells = {c: r for c, r in CELLS.items() if c in args.cells}
    rng = np.random.default_rng(0)
    res = {"protocol": "results/deep_prompts/size_skew_protocol.json", "runs_started": args.started,
           "stats_written": datetime.now().isoformat(timespec="seconds"), "seeds": args.seeds, "n_boot": args.n_boot,
           "units": {}}
    for unit, tag in UNITS.items():
        per, n_img = {}, {}
        for c, reg in cells.items():
            for s in SETS:
                got = runs.get(f"{s}_{reg}", {}).get(tag, {})
                if sorted(got) != seeds:
                    raise SystemExit(f"{s}_{reg} {tag}: runs missing, found {sorted(got)}")
                rows = []
                for k in seeds:
                    d = got[k]
                    seg = np.unique(d["test_clinic"].astype(int) * 100 + d["test_task"], return_inverse=True)[1]
                    rows.append((scores(d), seg, d["test_row"].astype(int)))
                per[c, s] = rows
                ds = dataset(s)
                n_img[ds] = max(n_img.get(ds, 0), 1 + max(int(r[2].max()) for r in rows))

        def acc(r, w):
            return np.array([CS.weighted_faa(r[0][m], r[1], w[r[2]]) for m in ("network", "sums", "mixture")])

        def table(pick, w, per=per):
            """cell -> mean accuracy (network, sums, mixture) over the settings"""
            return {c: np.mean([np.mean([acc(per[c, s][i], w[dataset(s)]) for i in pick(c, s)], 0) for s in SETS], 0)
                    for c in cells}

        def derive(t):
            out = {f"gain {c}": v[2] - v[0] for c, v in t.items()}
            out.update({f"mixture_minus_sums {c}": v[2] - v[1] for c, v in t.items()})
            for name, (a, b) in CONTRASTS.items():
                if a in t and b in t:
                    out[name] = out[f"gain {a}"] - out[f"gain {b}"]
            return out
        ones = {s: np.ones(n) for s, n in n_img.items()}
        t0 = table(lambda c, s: range(len(seeds)), ones)
        point = derive(t0)
        boot = {k: np.empty(args.n_boot) for k in point}
        for b in range(args.n_boot):
            w = {s: rng.poisson(1.0, n).astype(np.float64) for s, n in n_img.items()}
            for k, v in derive(table(lambda c, s: rng.integers(0, len(seeds), len(seeds)), w)).items():
                boot[k][b] = v
        res["units"][unit] = {
            "accuracy": {c: dict(zip(("network", "sums", "mixture"), (100 * v).tolist())) for c, v in t0.items()},
            "effects": {k: {"pp": 100 * float(point[k]),
                            "ci95_pp": [100 * float(np.percentile(boot[k], q)) for q in (2.5, 97.5)],
                            "p": float(min(1.0, 2 * min((boot[k] <= 0).mean(), (boot[k] >= 0).mean())))}
                        for k in point},
            "gain_per_setting": {f"{c} | {s}": 100 * float(np.mean([a[2] - a[0] for a in (acc(r, ones[dataset(s)])
                                                                                    for r in per[c, s])]))
                                 for c in cells for s in SETS}}
    ps = {f"{u}|{k}": v["effects"][k]["p"] for u, v in res["units"].items() for k in PRIMARY if k in v["effects"]}
    adj = CS.holm(ps)
    res["primary"] = {}
    for key, p in adj.items():
        u, k = key.split("|")
        e = res["units"][u]["effects"][k]
        res["primary"][key] = {**e, "p_holm": p, "supported": bool(e["pp"] > 0 and p < 0.05)}
        print(f"{key}: {e['pp']:+.2f} [{e['ci95_pp'][0]:+.2f}; {e['ci95_pp'][1]:+.2f}] Holm {p:.4f} "
              f"{'yes' if res['primary'][key]['supported'] else 'no'}")
    for u, v in res["units"].items():
        print(u, {k: round(e["pp"], 2) for k, e in v["effects"].items()})
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        dp = register()
        sys.argv = ["deep_prompts.py", *sys.argv[2:]]
        dp.main()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "stats"])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--started", default="")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    ap.add_argument("--out", required=True)
    stats(ap.parse_args())


if __name__ == "__main__":
    main()
