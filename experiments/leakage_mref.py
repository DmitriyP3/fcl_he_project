"""P2 (deterministic equivalent) against P3 (Monte Carlo on Gaussian surrogates) with few reference images
(results/deep_prompts/leakage_mref_protocol.json).

The leakage law (experiments/leakage_law.py, unchanged) estimated the spectrum from m_ref = 3000 public images;
P3 was registered there as secondary and came out slightly more accurate than P2 (MAE 0.0080 against 0.0095).
Here both predictors get the spectrum from m_ref in {300, 1000, 3000} public images, while the measured AUC of
the leverage attack on the Gram sum stays the same (same pool, same draws), on new seeds, embedding of 384:
does the random-matrix form lose its accuracy, or keep it, when n is far above m_ref?

    FCL_PROFILE=v2 python experiments/leakage_mref.py --out results/deep_prompts/leakage_mref.json
    python experiments/leakage_mref.py --stats results/deep_prompts/leakage_mref.json
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakage_law as LL  # noqa: E402

SEEDS = [1301, 1302, 1303, 1304, 1305]
MREFS = [300, 1000, 3000]
INFORMATIVE = (0.55, 0.95)


def run(flag, seed):
    import decrypt_model_privacy as DMP
    F0, _ = DMP.features(flag)
    F = F0[np.random.default_rng(seed).permutation(len(F0))]
    public, pool = F[:LL.N_PUBLIC], F[LL.N_PUBLIC:]
    out = {"dataset": flag, "seed": seed, "gram": []}
    for n in LL.NS_G:
        if n + min(n, LL.MAX_EVAL) > len(pool):
            continue
        for lam in LL.LAMS:
            rng = np.random.default_rng([seed, 384, n, int(lam * 100)])
            e = {"n": n, "lam": lam, "measured": LL.repeated(LL.measure_gram, n, LL.MAX_EVAL, pool, n, lam, rng)}
            for m in MREFS:
                pub = public[:m]
                plug = pub[:min(LL.N_PLUGIN, m)]
                e[f"p2_m{m}"] = LL.p2_gram(pub, plug, n, lam)
                e[f"p3_m{m}"] = LL.p3_gram(pub, plug, n, lam, seed=seed)
            out["gram"].append(e)
    return out


def _cells(runs):
    cells = {}
    for r in runs:
        for e in r["gram"]:
            cells.setdefault((r["dataset"], e["n"], e["lam"]), []).append(e)
    return {k: {f: float(np.mean([e[f] for e in v])) for f in v[0] if f not in ("n", "lam")} for k, v in cells.items()}


def stats(path, n_boot=5000):
    d = json.load(open(path))
    cells = _cells(d["runs"])
    keys = sorted(cells)
    by_ds = {}
    for i, k in enumerate(keys):
        by_ds.setdefault(k[0], []).append(i)

    def summary(err, idx):
        idx = np.asarray(idx)
        if len(idx) == 0:
            return None
        sub = {ds: [i for i in v if i in set(idx)] for ds, v in by_ds.items()}
        sub = {ds: v for ds, v in sub.items() if v}
        r = np.random.default_rng(1)
        boots = [float(np.mean(err[np.concatenate([r.choice(v, len(v), replace=True) for v in sub.values()])]))
                 for _ in range(n_boot)]
        return {"mean": float(np.mean(err[idx])), "ci95": [float(np.percentile(boots, 2.5)),
                                                          float(np.percentile(boots, 97.5))], "cells": int(len(idx))}

    meas = np.array([cells[k]["measured"] for k in keys])
    informative = [i for i in range(len(keys)) if INFORMATIVE[0] <= meas[i] <= INFORMATIVE[1]]
    res = {"protocol": "results/deep_prompts/leakage_mref_protocol.json", "runs_started": d.get("started", ""),
           "cells": len(keys), "informative_cells": len(informative), "per_mref": {}}
    for m in MREFS:
        e2 = np.abs(meas - np.array([cells[k][f"p2_m{m}"] for k in keys]))
        e3 = np.abs(meas - np.array([cells[k][f"p3_m{m}"] for k in keys]))
        gap = e2 - e3                                    # > 0: P3 more accurate
        res["per_mref"][m] = {
            "p2_mae": summary(e2, range(len(keys))), "p3_mae": summary(e3, range(len(keys))),
            "p2_minus_p3_abs_err": summary(gap, range(len(keys))),
            "informative": {"p2_mae": summary(e2, informative), "p3_mae": summary(e3, informative),
                            "p2_minus_p3_abs_err": summary(gap, informative)},
            "max_abs": {"p2": float(e2.max()), "p3": float(e3.max())}}
    g3 = res["per_mref"][3000]["p2_minus_p3_abs_err"]["ci95"]
    res["verdict"] = {
        "M1_p3_more_accurate_at_3000": g3[0] > 0,
        "M2_p2_mae_le_0.02_at_300": res["per_mref"][300]["p2_mae"]["ci95"][1] <= 0.02,
        "M3_p2_not_worse_than_p3_by_0.002_at_300_and_1000": all(
            res["per_mref"][m]["p2_minus_p3_abs_err"]["ci95"][1] <= 0.002 for m in (300, 1000)),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--stats")
    ap.add_argument("--datasets", nargs="*", default=LL.DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        out = a.stats.replace(".json", "_stats.json")
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps(res["verdict"]), "->", out)
        for m, v in res["per_mref"].items():
            print(m, "P2 %.4f P3 %.4f gap %+.4f [%+.4f, %+.4f]; informative P2 %.4f P3 %.4f" % (
                v["p2_mae"]["mean"], v["p3_mae"]["mean"], v["p2_minus_p3_abs_err"]["mean"],
                *v["p2_minus_p3_abs_err"]["ci95"], v["informative"]["p2_mae"]["mean"],
                v["informative"]["p3_mae"]["mean"]))
        return
    started = datetime.now().isoformat(timespec="seconds")
    runs, t0 = [], time.time()
    for flag in a.datasets:
        for s in a.seeds:
            runs.append(run(flag, s))
            print(f"{flag} seed {s} done ({time.time() - t0:.0f} s)", flush=True)
            json.dump({"started": started, "runs": runs}, open(a.out, "w"))


if __name__ == "__main__":
    main()
