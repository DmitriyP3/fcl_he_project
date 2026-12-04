"""Masks of the masked solve (what-to-decrypt, R1): the server's secret random matrices and a clinic-side check.

The confirmed runs (experiments/masked_solve_check.py, decrypt_model_privacy.py) drew the masks from seeded NumPy
generators so that every run can be repeated; a deployment must not, because whoever knows the seed can unmask the
decrypted matrix M = R (G + (c/a) I). Here the masks come from the operating system's cryptographic generator, and
the Haar-orthogonal matrix gets the sign correction of the QR factorisation (Mezzadri, 2007) that makes it exactly
Haar-distributed (the masked solve uses only the column norms of Q C, which do not depend on it).

The clinics cannot verify that the server drew R at random: a server that sends M with R = I (or any R a participant
knows) colludes with that participant, which the threat model excludes. check_masked_matrix catches the lazy cases
an honest-but-curious server would never produce but a careless implementation might: R = I or a scaled
identity (M symmetric), a diagonal R (M_ij / M_ji = r_i / r_j for every pair), and an ill-conditioned R that would
amplify the CKKS error. It is a sanity check, not a proof that R is random.
"""
from __future__ import annotations

import secrets

import numpy as np


def secure_rng() -> np.random.Generator:
    """A NumPy generator seeded with 256 bits from the operating system (secrets); never reused."""
    return np.random.default_rng(secrets.randbits(256))


def gaussian_mask(d: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """d x d matrix with i.i.d. standard normal entries (invertible with probability one)."""
    return (rng or secure_rng()).normal(size=(d, d))


def haar_orthogonal(d: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Haar-distributed orthogonal d x d matrix: QR of a Gaussian matrix with the signs of diag(R) folded into Q."""
    Z = (rng or secure_rng()).normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s[None, :]


def check_masked_matrix(M: np.ndarray, max_cond: float = 1e12) -> None:
    """Clinic-side sanity check of a decrypted masked matrix M = R A (A symmetric positive definite).

    Raises ValueError if M is (nearly) symmetric (R a multiple of the identity), if R is diagonal, or if M is so
    ill-conditioned that the solve would amplify the encryption error."""
    M = np.asarray(M, dtype=float)
    n = np.linalg.norm(M)
    if not np.isfinite(n) or n == 0:
        raise ValueError("masked matrix is zero or not finite")
    if np.linalg.norm(M - M.T) <= 1e-6 * n:
        raise ValueError("masked matrix is symmetric: the mask is (a multiple of) the identity")
    nz = (M != 0) & (M.T != 0)
    if nz.all():                                 # a diagonal R: M_ij / M_ji = r_i / r_j for every pair
        Lg = np.log(np.abs(M)) - np.log(np.abs(M.T))
        u = Lg.mean(1)
        res = Lg - (u[:, None] - u[None, :])
        if np.sqrt(np.mean(res ** 2)) <= 1e-6:
            raise ValueError("masked matrix is a row scaling of a symmetric matrix: the mask is diagonal")
    c = np.linalg.cond(M)
    if not np.isfinite(c) or c > max_cond:
        raise ValueError(f"masked matrix is ill-conditioned (cond {c:.1e})")
