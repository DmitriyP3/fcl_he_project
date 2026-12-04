"""Review 12: the two-sided masked solve (plaintext algebra and the colmix command of mhe) and the descriptive
statistics of experiments/review12_numbers.py."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core import mhe as MHE  # noqa: E402
from core.masks import check_masked_matrix, haar_orthogonal  # noqa: E402


def _data(rng, n=300, d=24, K=4):
    y = rng.integers(0, K, n)
    F = rng.normal(size=(n, d)) + 2.0 * np.eye(K, d)[y]
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    Y = np.eye(K)[y]
    return F.T @ F, F.T @ Y, Y.sum(0)


def test_two_sided_mask_hides_eigenvectors_and_keeps_the_solve():
    rng = np.random.default_rng(3)
    G, C, _ = _data(rng)
    d = G.shape[0]
    A = G + 0.05 * np.eye(d)
    R, S = haar_orthogonal(d, rng), haar_orthogonal(d, rng)
    M = R @ A @ S
    check_masked_matrix(M)
    # the spectrum is revealed, the conditioning is unchanged ...
    assert np.allclose(np.sort(np.linalg.svd(M, compute_uv=False)), np.sort(np.linalg.eigvalsh(A)))
    assert np.isclose(np.linalg.cond(M), np.linalg.cond(A))
    # ... but M^T M = S^T A^2 S, not A^2 as with a one-sided orthogonal mask
    assert not np.allclose(M.T @ M, A @ A, atol=1e-3)
    assert np.allclose((R @ A).T @ (R @ A), A @ A)
    # the clinics solve Z = M^-1 R C = S^T A^-1 C and the server's S gives A^-1 C exactly
    Z = np.linalg.solve(M, R @ C)
    assert np.allclose(S @ Z, np.linalg.solve(A, C), rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not MHE.available(), reason="mhe is not built")
def test_threshold_colmix_and_two_sided_solve():
    import masked_solve_twosided_check as TS
    from masked_solve_check import pack_cols, unpack_cols
    rng = np.random.default_rng(4)
    G, C, N = _data(rng)
    d, K = C.shape
    con = TS.TwoSidedConsortium(3, MHE.binary())
    try:
        g = con.encrypt(pack_cols(G), "G")
        c = con.encrypt(pack_cols(C), "C")
        # colmix alone: X S for a non-square S (24 -> 10 columns, three input and two output ciphertexts)
        S2 = rng.uniform(-1, 1, size=(d, 10))
        XS = unpack_cols(con.decrypt(con.colmix(S2, g, "XS", d)), d, 10)
        assert np.allclose(XS, G @ S2, rtol=1e-6, atol=1e-6)
        # the two-sided solve as in the check script
        R, S = haar_orthogonal(d, rng), haar_orthogonal(d, rng)
        rho_r, rho_s, ntot = np.abs(R).max(), np.abs(S).max(), N.sum()
        cc_a = 0.05
        Rn = R / (rho_r * ntot)
        M1 = con.matmul_raw(Rn, g, "M1", add=pack_cols(cc_a * Rn))
        Mm = unpack_cols(con.decrypt(con.colmix(S / rho_s, M1, "M", d)), d, d)
        A = G + cc_a * np.eye(d)
        assert np.allclose(Mm, Rn @ A @ S / rho_s, rtol=1e-7, atol=1e-9)
        RC = unpack_cols(con.decrypt(con.matmul_raw(R / rho_r, c, "V")), d, K)
        Z = np.linalg.solve(Mm, RC)
        zeta = np.abs(Z).max()
        SZ = unpack_cols(con.decrypt(con.matmul_raw(S / rho_s, con.encrypt(pack_cols(Z / zeta), "Z"), "SZ")), d, K)
        assert np.allclose(SZ * zeta / ntot, np.linalg.solve(A, C), rtol=1e-6, atol=1e-7)
        # colmix needs the rotation keys of gkgshare/gkgcombine -colmix: a consortium without them refuses
        import masked_solve_check as MS
        plain = MS.Consortium(3, MHE.binary())
        try:
            gp = plain.encrypt(pack_cols(G), "G")
            MHE.write_vec(plain.f("S.f64"), (S / rho_s).ravel())
            with pytest.raises(RuntimeError):
                plain.run("colmix", "-dir", plain.dir, "-mat", plain.f("S.f64"), "-rows", d, "-cols", d, "-dim", d,
                          "-in", gp, "-out", plain.f("y.ct"))
        finally:
            plain.close()
    finally:
        con.close()


def test_band_stats_signed_error_and_bands():
    import review12_numbers as R12
    cells = {("a", 1): (0.52, 0.53), ("a", 2): (0.70, 0.66), ("b", 1): (0.99, 0.995), ("b", 2): (0.80, 0.83)}
    out = R12.band_stats(cells, n_boot=50)
    assert out["all"]["cells"] == 4
    assert out["near_chance_lt_0.55"]["cells"] == 1
    assert out["informative_0.55_0.95"]["cells"] == 2
    assert np.isclose(out["informative_0.55_0.95"]["signed_pred_minus_meas"], (-0.04 + 0.03) / 2)
    assert np.isclose(out["informative_0.55_0.95"]["share_under_by_more_than_0.02"], 0.5)
    assert out["saturated_gt_0.95"]["cells"] == 1
