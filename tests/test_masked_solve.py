"""The masked solve: plaintext algebra (decrypt_model_privacy.masked_lda) and the matmul command of mhe."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core import mhe as MHE  # noqa: E402
from core.analytic import lda_weights  # noqa: E402


def _data(rng, n=300, d=24, K=4):
    y = rng.integers(0, K, n)
    F = rng.normal(size=(n, d)) + 2.0 * np.eye(K, d)[y]
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    Y = np.eye(K)[y]
    return F.T @ F, F.T @ Y, Y.sum(0)


def test_masked_lda_equals_lda():
    import decrypt_model_privacy as DMP
    rng = np.random.default_rng(0)
    G, C, N = _data(rng)
    N[2], C[:, 2] = 0.0, 0.0                    # a class without images
    R = rng.normal(size=(G.shape[0],) * 2)
    W, b, _ = DMP.masked_lda(G, C, N, R)
    W0, b0 = lda_weights(G, C, N, shrink=DMP.SHRINK)
    ok = np.isfinite(b0)
    assert np.allclose(W[:, ok], W0[:, ok], rtol=1e-8, atol=1e-8)
    assert np.allclose(b[ok], b0[ok], rtol=1e-8, atol=1e-8)
    assert np.isneginf(b[2])


@pytest.mark.skipif(not MHE.available(), reason="mhe is not built")
def test_threshold_matmul_and_masked_solve():
    import masked_solve_check as MS
    exe = MHE.binary()
    rng = np.random.default_rng(1)
    G, C, N = _data(rng)
    d, K = C.shape
    con = MS.Consortium(3, exe)
    try:
        g = con.encrypt(MS.pack_cols(G), "G")
        c = con.encrypt(MS.pack_cols(C), "C")
        R = rng.normal(size=(d, d))
        a, cc = 0.9 / (N.sum() - K), 1e-3
        Mm = MS.unpack_cols(con.decrypt(con.matmul(R, g, "M", add=MS.pack_cols((cc / a) * R))), d, d)
        RC = MS.unpack_cols(con.decrypt(con.matmul(R, c, "V")), d, K)
        assert np.allclose(Mm, R @ (G + (cc / a) * np.eye(d)), rtol=1e-9, atol=1e-9)
        assert np.allclose(RC, R @ C, rtol=1e-9, atol=1e-9)
        W1 = np.linalg.solve(Mm, RC)
        assert np.allclose(W1, np.linalg.solve(G + (cc / a) * np.eye(d), C), rtol=1e-7, atol=1e-7)
        # matmul without rotation keys of a consortium created without -solve is refused
        with pytest.raises(RuntimeError):
            con.run("matmul", "-dir", os.path.join(con.dir, "nope"), "-mat", "x", "-dim", 1, "-in", g, "-out", "y")
    finally:
        con.close()
