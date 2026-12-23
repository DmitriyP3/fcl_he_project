#!/usr/bin/env python3
"""L2P with the prompt pool AND the classifier head exchanged, learning rate and number of exchanges tuned.

In l2p_budget.py only the pool is exchanged and every clinic keeps its own head, while the one-shot sums pool what all
clinics know about the classes. Here the head travels with the pool. More exchanges can also hurt L2P (more
forgetting), so their number is chosen on validation images together with the learning rate. The chosen pair is trained
again on all training images and tested once.

    FCL_PROFILE=v2 python experiments/l2p_shared_head.py --seeds 161 162 163 164 165 --out FILE
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l2p_budget as B  # noqa: E402
import l2p_real as L  # noqa: E402

N_TASKS = 3


class SharedHeadClinic(L.Clinic):
    def pool_vec(self):
        return np.concatenate([super().pool_vec(), self.head_vec()])

    def set_pool(self, vec):
        n = self.W.numel() + self.b.numel()
        super().set_pool(vec[:-n])
        self.set_head(vec[-n:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--setups", nargs="+", default=B.SETUPS, choices=list(L.SETUPS))
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.003, 0.001])
    ap.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 5, 15, 30])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    from core.analytic import run_analytic_fcl
    from core.config import ExperimentConfig
    L.Clinic = SharedHeadClinic
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    done.setdefault("_meta", {"started": datetime.now().isoformat(timespec="seconds"),
                              "protocol": "results/deep_prompts/l2p_shared_head_protocol.json",
                              "exchanged": "prompt pool and classifier head", "rounds": args.rounds,
                              "lrs": args.lrs, "val_share": B.VAL_SHARE})

    def save():
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(done, f, indent=1)

    bb = L.Backbone()
    data = {}
    for f in sorted({L.SETUPS[s]["flag"] for s in args.setups}):
        Itr, ytr, Ite, yte = L.load_images(f)
        Itr, Ite = torch.from_numpy(Itr).to(L.DEV), torch.from_numpy(Ite).to(L.DEV)
        data[f] = (Itr, ytr, Ite, yte, bb.cls_features(Itr), bb.cls_features(Ite))
    vdata = B.val_data(data)
    for s in args.setups:
        for seed in args.seeds:
            rec = done.setdefault(f"{s}|seed={seed}", {"val": {}})
            if "test" in rec:
                continue
            clients = L._index_clients(L.SETUPS[s], seed, N_TASKS, data)
            fc = L._feature_clients(clients, data)
            cfg = ExperimentConfig(seed=seed, n_tasks=N_TASKS, protocol="cil")
            rec["method2"] = {c: run_analytic_fcl(cfg, fc, mode="fed", label_space="shared", classifier=c)["FAA"]
                              for c in ("ridge", "lda")}
            vcl = B.val_clients(clients, seed)
            for rounds in args.rounds:
                for lr in args.lrs:
                    k = f"{rounds} rounds, lr {lr:g}"
                    if k not in rec["val"]:
                        r = L.run_l2p(bb, vcl, vdata, seed, "fed", lr, N_TASKS, rounds, 10, 64)
                        rec["val"][k] = r["FAA"]
                        print(f"[val] {s} seed {seed} {k}: {r['FAA']:.4f} ({r['seconds']:.0f} s)", flush=True)
                        save()
            # ties: fewer exchanges, then the first rate
            rounds, lr = max(((n, x) for n in args.rounds for x in args.lrs),
                             key=lambda p: rec["val"][f"{p[0]} rounds, lr {p[1]:g}"])
            r = L.run_l2p(bb, clients, data, seed, "fed", lr, N_TASKS, rounds, 10, 64)
            rec["chosen"] = {"rounds": rounds, "lr": lr}
            rec["test"] = {"FAA": r["FAA"], "Forgetting": r["Forgetting"], "seconds": r["seconds"]}
            print(f"[test] {s} seed {seed} {rounds} rounds, lr {lr:g}: {r['FAA']:.4f}, {rec['method2']}", flush=True)
            save()
    summary = {}
    for s in args.setups:
        rows = [done[f"{s}|seed={x}"] for x in args.seeds]
        summary[s] = {"seeds": len(rows), "l2p_test_FAA": float(np.mean([r["test"]["FAA"] for r in rows])),
                      "ridge_FAA": float(np.mean([r["method2"]["ridge"] for r in rows])),
                      "lda_FAA": float(np.mean([r["method2"]["lda"] for r in rows])),
                      "chosen": [r["chosen"] for r in rows],
                      "lda_minus_l2p_pp_per_seed": [100 * (r["method2"]["lda"] - r["test"]["FAA"]) for r in rows]}
    done["_summary"] = summary
    done["_verdict"] = {"LB2-1_lda_above_l2p_every_seed_and_setting": all(
        min(v["lda_minus_l2p_pp_per_seed"]) > 0 for v in summary.values())}
    save()
    print(json.dumps(summary, indent=1), json.dumps(done["_verdict"]))


if __name__ == "__main__":
    main()
