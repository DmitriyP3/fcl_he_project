"""CKKS (TenSEAL) for parties running as separate processes and exchanging files.

Exchange files are npz archives read with allow_pickle=False, so a server
reading files from clinics never unpickles untrusted data.
"""
from __future__ import annotations

import json

import numpy as np

try:
    import tenseal as ts
    HAS_TENSEAL = True
except Exception:  # pragma: no cover
    HAS_TENSEAL = False

from .config import CKKSConfig


def _need():
    if not HAS_TENSEAL:
        raise RuntimeError("TenSEAL is required: pip install tenseal")


def make_contexts(cfg: CKKSConfig = None):
    """Generate keys; returns (secret_context_bytes, public_context_bytes)."""
    _need()
    cfg = cfg or CKKSConfig()
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=cfg.poly_modulus_degree,
                     coeff_mod_bit_sizes=list(cfg.coeff_mod_bit_sizes))
    ctx.global_scale = 2 ** cfg.scale_bits
    secret = ctx.serialize(save_secret_key=True)
    pub = ctx.copy()
    pub.make_context_public()
    return secret, pub.serialize()


def load_context(blob: bytes):
    _need()
    return ts.context_from(blob)


def has_secret_key(ctx) -> bool:
    return bool(ctx.has_secret_key())


def encrypt_vector(ctx, vec: np.ndarray, n_slots: int = None) -> list[bytes]:
    n_slots = n_slots or CKKSConfig().slots
    v = np.asarray(vec, dtype=np.float64)
    return [ts.ckks_vector(ctx, v[i:i + n_slots].tolist()).serialize()
            for i in range(0, len(v), n_slots)]


def add_ciphertexts(pub_ctx, updates: list[list[bytes]]) -> list[bytes]:
    """Sum over clinics in the public context (no secret key needed)."""
    if len({len(u) for u in updates}) != 1:
        raise ValueError("updates have different numbers of ciphertexts")
    acc = [ts.ckks_vector_from(pub_ctx, b) for b in updates[0]]
    for u in updates[1:]:
        acc = [a + ts.ckks_vector_from(pub_ctx, b) for a, b in zip(acc, u)]
    return [a.serialize() for a in acc]


def decrypt_vector(sec_ctx, blobs: list[bytes], length: int) -> np.ndarray:
    out = []
    for b in blobs:
        out.extend(ts.ckks_vector_from(sec_ctx, b).decrypt())
    return np.asarray(out[:length], dtype=np.float64)


def save_update(path: str, blobs: list[bytes], meta: dict) -> None:
    arrays = {f"ct{i}": np.frombuffer(b, dtype=np.uint8) for i, b in enumerate(blobs)}
    arrays["meta"] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"),
                                   dtype=np.uint8)
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def load_update(path: str):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(bytes(d["meta"]).decode("utf-8"))
        n = len([k for k in d.files if k.startswith("ct")])
        blobs = [bytes(d[f"ct{i}"]) for i in range(n)]
    return blobs, meta
