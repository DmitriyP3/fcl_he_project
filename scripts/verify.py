#!/usr/bin/env python3
"""Sanity checks of the encryption and update-transform code.

Every check prints OK or a line starting with "!!!".
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tenseal as ts  # noqa: E402

from core.attack import auc_score  # noqa: E402
from core.config import DefenseConfig, ExperimentConfig  # noqa: E402
from core.crypto import Aggregator  # noqa: E402
from core.metrics import apply_defense, norms  # noqa: E402


def header(title):
    print()
    print("=" * 70)
    print(f" {title}")
    print("=" * 70)


header("1. Does CKKS actually change the values (not a stub)?")
cfg = ExperimentConfig()
agg_plain = Aggregator(cfg, mode="plaintext")
agg_ckks = Aggregator(cfg, mode="ckks")
print(f"  backend plaintext = {agg_plain.backend_name()}")
print(f"  backend ckks      = {agg_ckks.backend_name()}")
rng = np.random.default_rng(0)
n_floats = cfg.pool.total_floats
updates = [rng.standard_normal(n_floats) * 0.01 for _ in range(3)]
r_plain = agg_plain.aggregate([u.copy() for u in updates])
r_ckks = agg_ckks.aggregate([u.copy() for u in updates])
diff = np.abs(r_plain - r_ckks)
rel = diff / (np.abs(r_plain) + 1e-12)
identical = np.array_equal(r_plain, r_ckks)
print(f"  bitwise identical:      {identical}")
print(f"  max absolute difference {diff.max():.3e}")
print(f"  median relative error   {np.median(rel):.3e}")
print("  !!! CKKS leaves the values unchanged: possible stub" if identical
      else "  OK: CKKS introduces approximation error")

header("2. Can an error of 1e-7 flip a predicted class?")
rng2 = np.random.default_rng(1)
n_samples, n_cls = 5000, 9
logits = rng2.standard_normal((n_samples, n_cls))
pred_a = logits.argmax(1)
perturb = rng2.standard_normal(logits.shape) * (np.abs(logits).mean() * 1e-7)
pred_b = (logits + perturb).argmax(1)
flips = int((pred_a != pred_b).sum())
print(f"  {n_samples} samples, {n_cls} classes: {flips} predictions flipped "
      f"(accuracy change {flips / n_samples:.6f})")

header("3. Traffic accounting")
sp = agg_plain.stats.summary()
sc = agg_ckks.stats.summary()
manual_plain = (n_floats * 8 * 3 * 2) / 1024
print(f"  pool: {n_floats} values")
print(f"  plaintext, by hand  = {manual_plain:.1f} KB/round")
print(f"  plaintext, measured = {sp['kb_per_round_total']:.1f} KB/round "
      f"(match: {abs(manual_plain - sp['kb_per_round_total']) < 1.0})")
print(f"  ckks, measured      = {sc['kb_per_round_total']:.1f} KB/round, "
      f"{sc['ciphertexts_per_client_per_round']} ciphertexts per client, "
      f"expansion {sc['kb_per_round_total'] / sp['kb_per_round_total']:.1f}x")

header("4. Normalisation makes the norms constant (by construction)")
for mode in ["none", "global", "percomponent"]:
    dcfg = DefenseConfig(mode=mode, C=0.3, C_K=0.3, C_P=0.3)
    sums, ks, ps = [], [], []
    for t in range(200):
        r = np.random.default_rng(t)
        scale = 10 ** r.uniform(-3, 0)
        dK = r.standard_normal(cfg.pool.keys_size) * scale
        dP = r.standard_normal(cfg.pool.prompts_size) * scale * r.uniform(0.2, 5)
        dK2, dP2 = apply_defense(dK, dP, dcfg)
        nk, npp = norms(dK2, dP2)
        ks.append(nk)
        ps.append(npp)
        sums.append(nk + npp)
    sums = np.array(sums)
    print(f"  {mode:<14} ||dK||={np.mean(ks):.4f}±{np.std(ks):.6f}  "
          f"||dP||={np.mean(ps):.4f}±{np.std(ps):.6f}  std of the sum={sums.std():.3e}")

header("5. Does normalisation preserve the direction of the update?")
r = np.random.default_rng(7)
dK = r.standard_normal(cfg.pool.keys_size) * 0.01
dP = r.standard_normal(cfg.pool.prompts_size) * 0.01
dcfg = DefenseConfig(mode="percomponent", C_K=0.3, C_P=0.3)
dK2, dP2 = apply_defense(dK.copy(), dP.copy(), dcfg)
cos_k = np.dot(dK, dK2) / (np.linalg.norm(dK) * np.linalg.norm(dK2))
cos_p = np.dot(dP, dP2) / (np.linalg.norm(dP) * np.linalg.norm(dP2))
print(f"  cosine(before, after): keys {cos_k:.10f}, prompts {cos_p:.10f}")

header("6. Key separation: can the server decrypt?")
print(f"  clients hold the secret key: {agg_ckks.ctx.has_secret_key()}")
print(f"  server holds the secret key: {agg_ckks.server_has_secret_key()}")
blob = ts.ckks_vector(agg_ckks.ctx, [1.0, 2.0, 3.0]).serialize()
try:
    ts.ckks_vector_from(agg_ckks.server_ctx, blob).decrypt()
    print("  !!! the server decrypted a ciphertext")
except Exception as e:
    print(f"  decryption on the server refused ({type(e).__name__}): OK")

header("7. Does the ciphertext length depend on the content?")
rng7 = np.random.default_rng(7)


def lens(scale, n=60):
    return np.array([len(ts.ckks_vector(agg_ckks.ctx,
                     (rng7.standard_normal(4096) * scale).tolist()).serialize()) for _ in range(n)])


z, b = lens(0.0), lens(1.0)
auc = auc_score(np.concatenate([b, z]).astype(float), np.array([1] * len(b) + [0] * len(z)))
print(f"  zero vector: mean length {z.mean():.1f} bytes; data vector: {b.mean():.1f} bytes")
print(f"  AUC of telling them apart by length: {auc:.3f} (0.5 = indistinguishable)")
print("  length varies with compression but not with the content" if abs(auc - 0.5) < 0.12
      else "  !!! the length may depend on the content")
