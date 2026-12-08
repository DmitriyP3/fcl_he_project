"""Development check behind the noise floor of sum_check amendment 4 (1e-4 instead of 1e-3 of amendment 3).

Development data only (PathMNIST, BloodMNIST; seeds 9700 + clinics; 30 rounds of 3 or 5 clinics of 150 images).
For each ridge of the quadratic form - the old check (1e-9 N), 2 tol_e with floor 1e-4 and with floor 1e-3,
tol_e = 1e-6 N + floor - it reports the largest honest trace(C^T (G + r I)^-1 C) / N and the share of rounds in
which a 1.25-fold and a 1.5-fold boost of the last clinic's C with shifted labels exceeds N (is caught).
This is the scratch script of 08.12 (run before amendment 4) made reproducible; same computation, JSON output.

    FCL_PROFILE=v2 python experiments/sum_check_floor_dev.py --out results/deep_prompts/sum_check_floor_dev.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.analytic import client_stats, feature_map  # noqa: E402

N_TR = 150


def quad(G, C, r):
    A = np.linalg.inv(G + r * np.eye(G.shape[0]))
    return float(np.trace(C.T @ A @ C))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pathmnist", "bloodmnist"])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"settings": vars(a), "cells": {}}
    for flag in a.datasets:
        z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
        K = int(z["y"].max()) + 1
        F, y = z["F"], z["y"].astype(int).ravel()
        for N in (3, 5):
            rng = np.random.default_rng(9700 + N)
            rows = {fl: [] for fl in ("old", "floor1e-4", "floor1e-3")}
            for _ in range(a.rounds):
                pick = rng.choice(len(y), N * N_TR, replace=False)
                Fm, ym = feature_map(F[pick].astype(np.float64)), y[pick]
                st = [client_stats(Fm[c * N_TR:(c + 1) * N_TR], ym[c * N_TR:(c + 1) * N_TR], K) for c in range(N)]
                G = sum(s[0] for s in st)
                Co = sum(s[1] for s in st[:-1])
                _, Cf = client_stats(Fm[(N - 1) * N_TR:], (ym[(N - 1) * N_TR:] + 1) % K, K)
                n = N * N_TR
                for fl, r in (("old", 1e-9 * n), ("floor1e-4", 2 * (1e-6 * n + 1e-4)),
                              ("floor1e-3", 2 * (1e-6 * n + 1e-3))):
                    rows[fl].append((quad(G, Co + st[-1][1], r) / n, quad(G, Co + 1.25 * Cf, r) / n,
                                     quad(G, Co + 1.5 * Cf, r) / n))
            cell = {fl: {"honest_ratio_max": float(np.max([v[0] for v in x])),
                         "caught_1.25_flip": float(np.mean([v[1] > 1 for v in x])),
                         "caught_1.5_flip": float(np.mean([v[2] > 1 for v in x]))} for fl, x in rows.items()}
            res["cells"][f"{flag}|N{N}"] = cell
            print(flag, N, json.dumps(cell), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
