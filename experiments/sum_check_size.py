"""How the sum check (core/sumcheck.py) weakens with the size of a round: with fewer images than the feature dimension
trace(C^T G^+ C) equals the count, with many more the honest value falls below it and a boosted C has room.

One repetition: 3 or 5 clinics of n images each (one dataset, v2 features); the last clinic sends the G of its images
and λ·C (labels y or y+1 mod K). No DP. Reported, not tested (sum_check_protocol amendment 1).

    FCL_PROFILE=v2 python experiments/sum_check_size.py --datasets pathmnist bloodmnist --reps 10 --seed 9250 \
        --out results/deep_prompts/sum_check_size_dev.json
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
from core.sumcheck import check_sum  # noqa: E402

SIZES = (50, 100, 150, 300, 600, 1000, 2000)
BOOSTS = (1.5, 2.0, 3.0, 5.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--clinics", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"settings": vars(a), "rows": {}}
    for di, flag in enumerate(a.datasets):
        z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
        F, y = z["F"], z["y"].astype(int).ravel()
        K = int(y.max()) + 1
        for N in a.clinics:
            for n in a.sizes:
                if N * n > len(y):
                    continue
                rng = np.random.default_rng(a.seed + 1000 * di + 10 * N + n)
                cases = {}
                for _ in range(a.reps):
                    pick = rng.choice(len(y), N * n, replace=False)
                    X, yy = feature_map(F[pick].astype(np.float64)), y[pick]
                    G, C = client_stats(X, yy, K)
                    tot = N * n
                    _, Ca = client_stats(X[-n:], yy[-n:], K)
                    ok, info = check_sum(G, C, tot)
                    cases.setdefault("honest", []).append((not ok, info["ratio_quad"]))
                    for lam in BOOSTS:
                        for flip in (False, True):
                            _, Cb = client_stats(X[-n:], (yy[-n:] + 1) % K if flip else yy[-n:], K)
                            ok, info = check_sum(G, C - Ca + lam * Cb, tot)
                            cases.setdefault(f"boost{lam:g}{'_flip' if flip else ''}", []).append(
                                (not ok, info["ratio_quad"]))
                summ = {k: {"n": len(v), "reject": float(np.mean([r for r, _ in v])),
                            "ratio_quad_min": float(np.min([q for _, q in v])),
                            "ratio_quad_max": float(np.max([q for _, q in v]))} for k, v in cases.items()}
                res["rows"][f"{flag}|N{N}|n{n}"] = {"total": N * n, "dim": int(G.shape[0]), "cases": summ}
                print(flag, N, n, N * n, {k: round(v["reject"], 2) for k, v in summ.items()},
                      "honest ratio max %.3f" % summ["honest"]["ratio_quad_max"], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
