#!/usr/bin/env python3
"""The hybrid (rule mix-r2 of experiments/hybrid_rules.py, unchanged) with method 2 on richer frozen features.

For every stored iterative run (per-image scores of deep_prompts.py --dump) the scores of ridge and LDA of method 2
are recomputed from the weights of experiments/rich_method2.py (same clinics, tasks and seeds) on the same test and
validation images; the rule is then applied unchanged. With the current features ("cls12") this reproduces the
stored scores of method 2 - checked for every run.

    python experiments/rich_hybrid.py --scores results/deep_prompts/scores_dev \
        --rich results/deep_prompts/scores_rich_dev \
        --features data/features_rich_v2 --test-set dev --crypto plaintext --seeds 1-3 --out-dir DIR
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rich_method2 import KINDS  # noqa: E402

from core.analytic import feature_map  # noqa: E402

RX = re.compile(r"^(?P<setup>.+?)_stream_(?P<tag>[a-z0-9+]+)_fed_lr_[0-9.e-]+_"
                r"(?P<crypto>\w+?)_seed_(?P<seed>\d+)\.npz$")


def combine(z, split, kind):
    return feature_map(np.concatenate([feature_map(z[f"{split}_{k}"]) for k in KINDS[kind]], axis=1))


def scores(F, rows, clinic, W, lda):
    out = np.empty((len(rows), W.shape[-1]), dtype=np.float64)
    for c in np.unique(clinic):
        m = clinic == c
        X = F[rows[m].astype(int)]
        out[m] = X @ W[c][:-1] + W[c][-1] if lda else X @ W[c]
    return out


def with_rich(d, r, z, kind="rich"):
    """A copy of the stored run d with ridge and LDA of method 2 replaced by those on `kind` features."""
    d2 = dict(d)
    for split, key in (("test", "te"), ("val", "va")):
        F = combine(z, key, kind)
        rows, cl = d[f"{split}_row"], d[f"{split}_clinic"].astype(int)
        d2[f"{split}_lda"] = scores(F, rows, cl, r[f"W_lda_{kind}"], True).astype(np.float32)
        if f"W_ridge_{kind}" in r:
            d2[f"{split}_ridge"] = scores(F, rows, cl, r[f"W_ridge_{kind}"], False).astype(np.float32)
    return d2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--rich", required=True)
    ap.add_argument("--features", default=os.path.join(ROOT, "data", "features_rich_v2"))
    ap.add_argument("--test-set", required=True)
    ap.add_argument("--crypto", default="threshold")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out-dir", required=True, help="per-image scores of the stored runs with rich method 2 added")
    args = ap.parse_args()
    lo, _, hi = args.seeds.partition("-")
    seeds = set(range(int(lo), int(hi or lo) + 1))
    os.makedirs(args.out_dir, exist_ok=True)
    feats, n, worst = {}, 0, 0
    for f in sorted(glob.glob(os.path.join(args.scores, "*.npz"))):
        m = RX.match(os.path.basename(f))
        if not m or int(m["seed"]) not in seeds or m["crypto"] != args.crypto:
            continue
        rf = os.path.join(args.rich, f"{m['setup']}_plaintext_seed_{m['seed']}.npz")
        if not os.path.exists(rf):
            continue
        d, r = dict(np.load(f)), dict(np.load(rf))
        if "val_ldac" in d:
            continue
        import deep_prompts as DP
        flag = DP.SETUPS[m["setup"]]["flag"]
        if flag not in feats:
            feats[flag] = dict(np.load(os.path.join(args.features, f"{flag}_{args.test_set}.npz")))
        z = feats[flag]
        chk = with_rich(d, r, z, "cls12")          # must reproduce the stored LDA of method 2
        # the stored runs computed features on the GPU under autocast (float16, l2p_real.Backbone.cls_features), these
        # are float32 on the CPU: near-ties may flip (up to ~2 % of the images on TissueMNIST), nothing more; the
        # current-feature hybrid is therefore recomputed from the same float32 features (cpu_*) for the comparison
        bad = int((chk["test_lda"].argmax(1) != d["test_lda"].argmax(1)).sum())
        bad_v = int((chk["val_lda"].argmax(1) != d["val_lda"].argmax(1)).sum())
        if bad > 0.03 * len(d["test_y"]) or bad_v > 0.03 * len(d["val_y"]):     # a real mismatch, not a near-tie
            raise SystemExit(f"{os.path.basename(f)}: current-feature LDA differs on {bad} test / "
                             f"{bad_v} validation images")
        worst = max(worst, (bad + bad_v) / (len(d["test_y"]) + len(d["val_y"])))
        d2 = with_rich(d, r, z, "rich")
        # the hybrid with method 2 recomputed on the same CPU features (current and rich) is stored as well, so that
        # the comparison rich vs current is made under identical conditions
        d2.update({f"cpu_{k}": v for k, v in chk.items() if k in ("test_lda", "val_lda", "test_ridge", "val_ridge")})
        np.savez_compressed(os.path.join(args.out_dir, os.path.basename(f)), **d2)
        n += 1
    print(f"{n} runs written to {args.out_dir} (method 2 on rich features); current-feature check passed for all, "
          "largest share of images whose current-feature LDA answer differs from the stored GPU run "
          f"{100 * worst:.2f} %")


if __name__ == "__main__":
    main()
