#!/usr/bin/env python3
"""Upload cost of encryption for different units of encryption.

Measures real TenSEAL ciphertext sizes and timings with the experiment
parameters (N = 8192, 60-40-40-60, 128-bit) and derives the per-client upload
per round for:

    pool        the prompt pool (v1: 11 520 values, v2: 23 040)
    full_model  the whole backbone update of the profile (core/profile.py: ViT-Tiny 5 524 416
                parameters in v1, ViT-Small 21 665 664 in v2)
    cls         per-image features, one ciphertext per image, and densely
                packed (S // feature dimension vectors per ciphertext)

    python experiments/comm_compare.py --samples 500 1000 3000 10000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.config import ExperimentConfig  # noqa: E402
from core.profile import FEATURE_DIM, PROFILE  # noqa: E402

try:
    import tenseal as ts
except ImportError as e:
    raise SystemExit("TenSEAL is required: pip install tenseal") from e

BACKBONE_PARAMS = {"v1": ("ViT-Tiny", 5_524_416), "v2": ("ViT-Small", 21_665_664)}  # without the head
BB_NAME, BB_PARAMS = BACKBONE_PARAMS[PROFILE]
CLS_DIM = FEATURE_DIM


def measure(cfg, reps=20):
    c = cfg.ckks
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=c.poly_modulus_degree,
                     coeff_mod_bit_sizes=list(c.coeff_mod_bit_sizes))
    ctx.global_scale = 2 ** c.scale_bits
    pub = ctx.copy()
    pub.make_context_public()
    sctx = ts.context_from(pub.serialize())
    rng = np.random.default_rng(0)

    fresh, agg, t_enc, t_agg, t_dec = [], [], [], [], []
    for _ in range(reps):
        vs = [rng.standard_normal(c.slots) * 0.01 for _ in range(3)]
        t0 = time.perf_counter()
        blobs = [ts.ckks_vector(ctx, v.tolist()).serialize() for v in vs]
        t1 = time.perf_counter()
        acc = ts.ckks_vector_from(sctx, blobs[0])
        for b in blobs[1:]:
            acc = acc + ts.ckks_vector_from(sctx, b)
        out = (acc * (1.0 / 3)).serialize()
        t2 = time.perf_counter()
        ts.ckks_vector_from(ctx, out).decrypt()
        t3 = time.perf_counter()
        fresh.append(np.mean([len(b) for b in blobs]))
        agg.append(len(out))
        t_enc.append((t1 - t0) / 3 * 1000)
        t_agg.append((t2 - t1) * 1000)
        t_dec.append((t3 - t2) * 1000)
    return {
        "slots": c.slots,
        "fresh_ct_bytes": float(np.mean(fresh)),
        "aggregated_ct_bytes": float(np.mean(agg)),
        "encrypt_ms_per_ct": float(np.mean(t_enc)),
        "aggregate_3_ms_per_ct": float(np.mean(t_agg)),
        "decrypt_ms_per_ct": float(np.mean(t_dec)),
    }


def human(nbytes):
    for unit, div in [("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)]:
        if nbytes >= div:
            return f"{nbytes / div:.2f} {unit}"
    return f"{nbytes:.0f} B"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, nargs="+", default=[500, 1000, 3000, 10000])
    ap.add_argument("--out", default="results/comm/comm_compare.json")
    args = ap.parse_args()

    cfg = ExperimentConfig()
    m = measure(cfg)
    S = m["slots"]
    pool_ct = math.ceil(cfg.pool.total_floats / S)
    full_ct = math.ceil(BB_PARAMS / S)
    per_ct = S // CLS_DIM

    print("=" * 78)
    print(" TenSEAL measurements (N=8192, 60-40-40-60, 128-bit)")
    print("=" * 78)
    print(f"  slots per ciphertext:      {S}")
    print(f"  fresh ciphertext:          {human(m['fresh_ct_bytes'])}")
    print(f"  aggregated ciphertext:     {human(m['aggregated_ct_bytes'])}")
    print(f"  encrypt one ciphertext:    {m['encrypt_ms_per_ct']:.1f} ms")
    print(f"  decrypt one ciphertext:    {m['decrypt_ms_per_ct']:.1f} ms")

    rows = []

    def row(name, n_ct, note):
        up = n_ct * m["fresh_ct_bytes"]
        rows.append({"approach": name, "ciphertexts": n_ct, "upload_bytes": up,
                     "encrypt_s": n_ct * m["encrypt_ms_per_ct"] / 1000, "note": note})

    row("pool (prompt pool)", pool_ct, "independent of the number of images and tasks")
    row(f"full_model (whole {BB_NAME})", full_ct, "independent of the number of images")
    for n in args.samples:
        row(f"cls, 1 image per ciphertext, N={n}", n, "grows with the number of images")
    for n in args.samples:
        row(f"cls, {per_ct} images per ciphertext, N={n}", math.ceil(n / per_ct),
            "grows with the number of images")

    base = rows[0]["upload_bytes"]
    print("\n" + "=" * 78)
    print(" UPLOAD PER CLIENT PER ROUND")
    print("=" * 78)
    print(f"{'approach':<42}{'ciphertexts':>12}{'size':>12}{'encrypt':>12}{'x pool':>9}")
    for r in rows:
        print(f"{r['approach']:<42}{r['ciphertexts']:>12}{human(r['upload_bytes']):>12}"
              f"{r['encrypt_s']:>10.1f} s{r['upload_bytes'] / base:>9.0f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"measured": m, "rows": rows,
                   "pool_floats": cfg.pool.total_floats,
                   "backbone": BB_NAME, "backbone_params": BB_PARAMS,
                   "vit_tiny_params": BACKBONE_PARAMS["v1"][1]}, f, indent=2, ensure_ascii=False)
    print(f"\n  saved: {args.out}")


if __name__ == "__main__":
    main()
