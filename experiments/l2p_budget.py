#!/usr/bin/env python3
"""L2P with the exchange budget of SLCA and the learning rate chosen on validation images
(results/deep_prompts/l2p_budget_protocol.json).

The earlier L2P runs (experiments/l2p_real.py, unchanged) used 15 exchanges per task and reported two fixed learning
rates. SLCA, the strongest head, used 30 exchanges per task. Here the pool is exchanged 30 times per task; for every
seed the learning rate is picked from LRS by the final accuracy on a validation split (20 % of each clinic's training
images of every task, never the test images); the run with the chosen rate is then repeated on all training images and
its test FAA is reported. The same splits give method 2 (ridge and LDA from the one-shot sums) for comparison.

    FCL_PROFILE=v2 python experiments/l2p_budget.py --out results/l2p_real/l2p_budget.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l2p_real as L  # noqa: E402

LRS = [0.03, 0.01, 0.003, 0.001]
SEEDS = [131, 132, 133, 134, 135]
SETUPS = ["path_n1000", "path_n150_noniid", "blood_n150_noniid"]
VAL_SHARE = 0.2


def val_clients(clients, seed):
    """The same clinics with VAL_SHARE of every task's training images held out as 'test' images; the image arrays
    of the validation run are the training arrays (see val_data)."""
    rng = np.random.default_rng([seed, 7])
    out = []
    for cd, flag in clients:
        c = copy.deepcopy(cd)
        for t in c.tasks:
            n = len(t.X_train)
            perm = rng.permutation(n)
            k = int(round(VAL_SHARE * n)) if n >= 5 else 0
            va, tr = perm[:k], perm[k:]
            t.X_test, t.y_test = t.X_train[va], t.y_train[va]
            t.X_train, t.y_train = t.X_train[tr], t.y_train[tr]
        out.append((c, flag))
    return out


def val_data(data):
    return {f: (Itr, ytr, Itr, ytr, Qtr, Qtr) for f, (Itr, ytr, _, _, Qtr, _) in data.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--setups", nargs="+", default=SETUPS, choices=list(L.SETUPS))
    ap.add_argument("--lrs", type=float, nargs="+", default=LRS)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    from core.analytic import run_analytic_fcl
    from core.config import ExperimentConfig
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    done.setdefault("_meta", {"started": datetime.now().isoformat(timespec="seconds"),
                              "protocol": "results/deep_prompts/l2p_budget_protocol.json", "rounds": args.rounds,
                              "lrs": args.lrs, "val_share": VAL_SHARE})

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1)

    bb = L.Backbone()
    flags = sorted({L.SETUPS[s]["flag"] for s in args.setups})
    data = {}
    for f in flags:
        Itr, ytr, Ite, yte = L.load_images(f)
        Itr_g, Ite_g = torch.from_numpy(Itr).to(L.DEV), torch.from_numpy(Ite).to(L.DEV)
        data[f] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        print(f"[data] {f}: train {len(ytr)}, test {len(yte)}", flush=True)
    vdata = val_data(data)
    for s in args.setups:
        for seed in args.seeds:
            key = f"{s}|seed={seed}"
            if key in done and "test" in done[key]:
                continue
            rec = done.setdefault(key, {"val": {}})
            clients = L._index_clients(L.SETUPS[s], seed, 3, data)
            if "method2" not in rec:
                fc = L._feature_clients(clients, data)
                cfg = ExperimentConfig(seed=seed, n_tasks=3, protocol="cil")
                rec["method2"] = {c: run_analytic_fcl(cfg, fc, mode="fed", label_space="shared", classifier=c)["FAA"]
                                  for c in ("ridge", "lda")}
            vcl = val_clients(clients, seed)
            for lr in args.lrs:
                if str(lr) in rec["val"]:
                    continue
                r = L.run_l2p(bb, vcl, vdata, seed, "fed", lr, 3, args.rounds, 10, 64)
                rec["val"][str(lr)] = {"FAA": r["FAA"], "Forgetting": r["Forgetting"], "seconds": r["seconds"]}
                print(f"[val] {key} lr={lr}: validation FAA {r['FAA']:.4f} ({r['seconds']:.0f} s)", flush=True)
                save()
            best = max(args.lrs, key=lambda x: rec["val"][str(x)]["FAA"])
            t0 = time.time()
            r = L.run_l2p(bb, clients, data, seed, "fed", best, 3, args.rounds, 10, 64)
            rec["chosen_lr"] = best
            rec["test"] = {"FAA": r["FAA"], "Forgetting": r["Forgetting"], "seconds": time.time() - t0}
            print(f"[test] {key} lr={best}: FAA {r['FAA']:.4f}, method 2 {rec['method2']}", flush=True)
            save()
    summary = {}
    for s in args.setups:
        rows = [done[f"{s}|seed={x}"] for x in args.seeds if "test" in done.get(f"{s}|seed={x}", {})]
        if rows:
            summary[s] = {"seeds": len(rows), "l2p_test_FAA": float(np.mean([r["test"]["FAA"] for r in rows])),
                          "ridge_FAA": float(np.mean([r["method2"]["ridge"] for r in rows])),
                          "lda_FAA": float(np.mean([r["method2"]["lda"] for r in rows])),
                          "chosen_lrs": [r["chosen_lr"] for r in rows],
                          "lda_minus_l2p_pp_per_seed": [100 * (r["method2"]["lda"] - r["test"]["FAA"]) for r in rows]}
    done["_summary"] = summary
    done["_verdict"] = {"B1_lda_above_l2p_every_seed_and_setting": bool(summary) and all(
        min(v["lda_minus_l2p_pp_per_seed"]) > 0 for v in summary.values())}
    save()
    print(json.dumps(summary, indent=1), json.dumps(done["_verdict"]))


if __name__ == "__main__":
    main()
