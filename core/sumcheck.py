"""Consistency of a decrypted sum of method-2 statistics with the declared number of images.

Every image contributes f fᵀ to G and f to exactly one column of C, with ||f|| = 1. For N images with class counts
n (Σ n = N) the second-moment matrix of the pairs (f, y) is

    M = [[G, C], [Cᵀ, diag(n)]]  ⪰ 0,

so, without knowing n,

    (a) trace(G) = N                               (checked in clinic_tool since tool_guard)
    (b) Σ_k ||C_k|| ≤ Σ_k n_k = N                  (each column is a sum of n_k unit vectors)
    (c) trace(Cᵀ G⁺ C) ≤ trace(diag(n)) = N         (Schur complement of M)

(c) is an equality when the N features are linearly independent (N ≤ d) and is close to N above that. A clinic that
inflates its C relative to its G and its declared count (a boosted or "model replacement" update) breaks (b) or (c);
statistics that come from real labelled unit-norm features, poisoned labels included, never do. With DP noise of
standard deviation σ per packed entry (off-diagonal G entries σ/√2), (c) uses G + εI with ε above the noise's spectral
norm, and both bounds get a noise allowance computed from the decrypted values.
"""
from __future__ import annotations

import numpy as np

Z = 6.0     # allowance in standard deviations of the DP noise


def check_sum(G, C, declared: int, noise_var: float = 0.0):
    """(ok, info) for decrypted G (d×d), C (d×K), the declared total and the summed DP noise variance Σσ²."""
    G = np.asarray(G, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    d, K = C.shape
    N = float(declared)
    sigma = float(np.sqrt(max(noise_var, 0.0)))
    cols = np.linalg.norm(C, axis=0)
    a = float(cols.sum())
    tol_a = 1e-6 * N + 1e-3 + K * sigma * (np.sqrt(d) + Z)
    # G + εI: ε above the spectral norm of the noise (≈ 2σ√d for a symmetric Gaussian matrix), at least a tiny ridge
    eps = max(1e-9 * max(N, 1.0), Z / 2 * sigma * 2 * np.sqrt(d)) if sigma > 0 else 1e-9 * max(N, 1.0)
    A = np.linalg.inv(G + eps * np.eye(d))
    A = (A + A.T) / 2
    b = float(np.trace(C.T @ A @ C))
    if sigma > 0:
        # C = C₀ + E: tr(Eᵀ A E) has mean σ² K tr(A); the cross term 2 tr(C₀ᵀ A E) has sd 2σ ||A C₀||_F
        tol_b = (sigma ** 2 * K * float(np.trace(A)) + Z * sigma ** 2 * np.sqrt(2 * K) * float(np.linalg.norm(A))
                 + Z * 2 * sigma * float(np.linalg.norm(A @ C)))
    else:
        tol_b = 0.0
    tol_b += 1e-6 * N + 1e-3
    info = {"declared": N, "col_norm_sum": a, "tol_col_norm": float(tol_a), "quad": b, "tol_quad": float(tol_b),
            "eps": float(eps), "ratio_col_norm": a / N if N else None, "ratio_quad": b / N if N else None}
    ok = (a <= N + tol_a) and (b <= N + tol_b)
    return bool(ok), info
