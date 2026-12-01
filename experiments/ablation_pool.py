#!/usr/bin/env python3
"""Ablation of the shared prompt pool (method 1, plaintext aggregation).

Part "pool" (two federations, cil and til):
    fed     the pool is trained and averaged across clinics
    local   the pool is trained without exchange
    frozen  the pool is not trained (random initialisation)
    zero    no pool at all; only the local head is trained

Part "single" (one dataset split between 3 clinics of the same specialty):
    local          pool and head trained locally
    local_head     no pool, local head
    fed_pool       pool exchanged
    fed_head       no pool, head exchanged (FedAvg of a linear head)
    fed_pool_head  pool and head exchanged

    python experiments/ablation_pool.py
    python experiments/ablation_pool.py --part single
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.config import ExperimentConfig, TrainConfig  # noqa: E402
from core.data import build_federation  # noqa: E402
from core.federation import build_clients, evaluate_all, local_training  # noqa: E402
from core.metrics import summarize  # noqa: E402
from core.profile import features_file  # noqa: E402


class Noop:
    """Optimizer that leaves the pool unchanged."""
    def step(self, *a, **k):
        pass


def run(seed, mode, lr, protocol="cil", tasks=3, rounds=15,
        feats=None, batches=10):
    cfg = ExperimentConfig(seed=seed, n_tasks=tasks, protocol=protocol,
                           features_path=os.path.join(ROOT, feats or features_file("primary")))
    cfg.train = TrainConfig(lr=lr, rounds_per_task=rounds, batches_per_round=batches, batch_size=64)
    cd = build_federation(cfg, verbose=False)
    rng = np.random.default_rng(cfg.seed)
    clients = build_clients(cfg, cd)
    if mode == "frozen":
        for c in clients:
            c._pool_opt = (Noop(), Noop())
    if mode == "zero":
        for c in clients:
            c.pool.keys[:] = 0
            c.pool.prompts[:] = 0
            c._pool_opt = (Noop(), Noop())
    T = cfg.n_tasks
    R = np.zeros((T, T))
    for t in range(T):
        for c, d in zip(clients, cd):
            c.ensure_head(t, len(d.tasks[t].global_classes))
        for _ in range(rounds):
            bk = [c.pool.keys.copy() for c in clients]
            bp = [c.pool.prompts.copy() for c in clients]
            local_training(cfg, clients, cd, t, rng)
            if mode == "fed":
                ak = np.mean([c.pool.keys - b for c, b in zip(clients, bk)], axis=0)
                ap = np.mean([c.pool.prompts - b for c, b in zip(clients, bp)], axis=0)
                for i, c in enumerate(clients):
                    c.pool.keys = bk[i] + ak
                    c.pool.prompts = bp[i] + ap
        evaluate_all(cfg, clients, cd, t, R)
    return summarize(R)


def run_single(seed, mode, lr, name, feats, n_per, alpha, tasks=3, rounds=15, batches=10):
    from core.analytic import build_single_specialty
    cfg = ExperimentConfig(seed=seed, n_tasks=tasks, protocol="cil")
    cfg.train = TrainConfig(lr=lr, rounds_per_task=rounds, batches_per_round=batches, batch_size=64)
    cd = build_single_specialty(os.path.join(ROOT, feats), name, seed, 3, n_per, tasks, alpha)
    rng = np.random.default_rng(cfg.seed)
    clients = build_clients(cfg, cd)
    fed_pool = mode in ("fed_pool", "fed_pool_head")
    fed_head = mode in ("fed_pool_head", "fed_head")
    if mode in ("fed_head", "local_head"):
        for c in clients:
            c.pool.keys[:] = 0
            c.pool.prompts[:] = 0
            c._pool_opt = (Noop(), Noop())
    T = cfg.n_tasks
    R = np.zeros((T, T))
    for t in range(T):
        for c, d in zip(clients, cd):
            c.ensure_head(t, len(d.tasks[t].global_classes))
        if t == 0 and fed_head:
            W0, b0 = clients[0].heads["all"]
            for c in clients[1:]:
                c.heads["all"][0][:] = W0
                c.heads["all"][1][:] = b0
        for _ in range(rounds):
            bk = [c.pool.keys.copy() for c in clients]
            bp = [c.pool.prompts.copy() for c in clients]
            bW = [c.heads["all"][0].copy() for c in clients]
            bb = [c.heads["all"][1].copy() for c in clients]
            local_training(cfg, clients, cd, t, rng)
            if fed_pool:
                ak = np.mean([c.pool.keys - b for c, b in zip(clients, bk)], axis=0)
                ap = np.mean([c.pool.prompts - b for c, b in zip(clients, bp)], axis=0)
                for i, c in enumerate(clients):
                    c.pool.keys = bk[i] + ak
                    c.pool.prompts = bp[i] + ap
            if fed_head:
                aW = np.mean([c.heads["all"][0] - b for c, b in zip(clients, bW)], axis=0)
                ab = np.mean([c.heads["all"][1] - b for c, b in zip(clients, bb)], axis=0)
                for i, c in enumerate(clients):
                    c.heads["all"][0][:] = bW[i] + aW
                    c.heads["all"][1][:] = bb[i] + ab
        evaluate_all(cfg, clients, cd, t, R)
    return summarize(R)


def part_single(args):
    out = {}
    path = os.path.join(ROOT, args.out, "ablation_single.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    regimes = [(60, None), (60, 0.3)] if args.quick else [(1000, None), (150, None), (150, 0.3)]
    for name, feats in [("almaty_pathmnist", args.primary),
                        ("karaganda_bloodmnist", args.primary),
                        ("clinic_organ", args.external)]:
        if not os.path.exists(os.path.join(ROOT, feats)):
            continue
        for n_per, alpha in regimes:
            for lr in args.lrs:
                for mode in ["local", "local_head", "fed_pool", "fed_head", "fed_pool_head"]:
                    rs = [run_single(s, mode, lr, name, feats, n_per, alpha,
                                     rounds=args.rounds, batches=args.batches) for s in args.seeds]
                    faa = np.array([r["FAA"] for r in rs])
                    fg = np.array([r["Forgetting"] for r in rs])
                    key = f"{name} n={n_per} alpha={alpha} lr={lr} {mode}"
                    out[key] = {"FAA": faa.tolist(), "Fg": fg.tolist()}
                    print(f"{key:62s} FAA {faa.mean():.4f} ± {faa.std():.4f}   "
                          f"forgetting {fg.mean():.4f}", flush=True)
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(out, f, indent=1, ensure_ascii=False)


def part_pool(args):
    out = {}
    for tag, feats in [("primary", args.primary), ("external", args.external)]:
        if not os.path.exists(os.path.join(ROOT, feats)):
            continue
        for protocol in ["cil", "til"]:
            for lr in args.lrs:
                for mode in ["fed", "local", "frozen", "zero"]:
                    rs = [run(s, mode, lr, protocol, rounds=args.rounds, feats=feats,
                              batches=args.batches) for s in args.seeds]
                    faa = np.array([r["FAA"] for r in rs])
                    fg = np.array([r["Forgetting"] for r in rs])
                    key = f"{tag} {protocol} lr={lr} {mode}"
                    out[key] = {"FAA": faa.tolist(), "Fg": fg.tolist()}
                    print(f"{key:40s} FAA {faa.mean():.4f} ± {faa.std():.4f}   "
                          f"forgetting {fg.mean():.4f} ± {fg.std():.4f}", flush=True)
    os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
    with open(os.path.join(ROOT, args.out, "ablation_pool.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--part", choices=["pool", "single"], default="pool")
    ap.add_argument("--primary", default=features_file("primary"))
    ap.add_argument("--external", default=features_file("external"))
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.001, 0.01])
    ap.add_argument("--out", default="results/ablation_pool")
    ap.add_argument("--quick", action="store_true", help="small sizes for code checks")
    args = ap.parse_args()
    if args.part == "single":
        part_single(args)
    else:
        part_pool(args)


if __name__ == "__main__":
    main()
