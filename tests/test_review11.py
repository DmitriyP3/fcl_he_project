"""Post hoc checks added after review 11: secure masks of the masked solve, the LiRA add-on of the what-to-decrypt
attacks and the robustness analysis of the leakage predictor."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core import masks as K  # noqa: E402
from core import mhe as MHE  # noqa: E402
from core.analytic import lda_weights  # noqa: E402


def _sums(rng, n=400, d=24, k=4):
    y = rng.integers(0, k, n)
    F = rng.normal(size=(n, d)) + 2.0 * np.eye(k, d)[y]
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    Y = np.eye(k)[y]
    return F.T @ F, F.T @ Y, Y.sum(0)


def test_secure_masks_are_fresh_and_haar_orthogonal():
    Q1, Q2 = K.haar_orthogonal(30), K.haar_orthogonal(30)
    assert np.allclose(Q1.T @ Q1, np.eye(30), atol=1e-12)
    assert not np.allclose(Q1, Q2)
    R1, R2 = K.gaussian_mask(30), K.gaussian_mask(30)
    assert not np.allclose(R1, R2)


def test_clinic_check_rejects_identity_and_diagonal_masks():
    rng = np.random.default_rng(0)
    G, _, _ = _sums(rng)
    A = G + 0.05 * np.eye(len(G))
    K.check_masked_matrix(K.gaussian_mask(len(G)) @ A)
    for R in (np.eye(len(G)), 2.5 * np.eye(len(G)), np.diag(rng.normal(size=len(G)))):
        with pytest.raises(ValueError):
            K.check_masked_matrix(R @ A)


def test_masked_lda_with_secure_masks_equals_lda():
    import decrypt_model_privacy as DMP
    rng = np.random.default_rng(1)
    G, C, N = _sums(rng)
    W, b, rel = DMP.masked_lda(G, C, N, K.gaussian_mask(len(G)))
    K.check_masked_matrix(rel[3])
    W0, b0 = lda_weights(G, C, N, shrink=DMP.SHRINK)
    assert np.allclose(W, W0, rtol=1e-8, atol=1e-8) and np.allclose(b, b0, rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(not MHE.available(), reason="mhe is not built")
def test_threshold_masked_solve_with_secure_masks():
    import masked_solve_check as MS
    rng = np.random.default_rng(2)
    G, C, N = _sums(rng)
    d, k = C.shape
    con = MS.Consortium(3, MHE.binary())
    try:
        g, c = con.encrypt(MS.pack_cols(G), "G"), con.encrypt(MS.pack_cols(C), "C")
        R = K.gaussian_mask(d)
        a, cc = 0.9 / (N.sum() - k), 1e-3
        Mm = MS.unpack_cols(con.decrypt(con.matmul(R, g, "M", add=MS.pack_cols((cc / a) * R))), d, d)
        K.check_masked_matrix(Mm)
        RC = MS.unpack_cols(con.decrypt(con.matmul(R, c, "V")), d, k)
        W1 = np.linalg.solve(Mm, RC)
        assert np.allclose(W1, np.linalg.solve(G + (cc / a) * np.eye(d), C), rtol=1e-7, atol=1e-7)
    finally:
        con.close()


def _prompt_privacy_without_torch(monkeypatch):
    """prompt_privacy imports torch at module level, but the attack scripts use only its NumPy function tpr_at. In
    an environment without torch (CI), load that function's own source from the file into a stand-in module."""
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    import ast
    import types
    path = os.path.join(ROOT, "experiments", "prompt_privacy.py")
    src = open(path, encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "tpr_at")
    mod = types.ModuleType("prompt_privacy")
    mod.np = np
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), mod.__dict__)
    monkeypatch.setitem(sys.modules, "prompt_privacy", mod)


def test_lira_addon_reproduces_the_confirmed_federation(monkeypatch):
    """decrypt_model_lira rebuilds the federation of decrypt_model_privacy.run (same candidates) and captures the
    scores of the pre-specified attacks without changing their AUCs."""
    _prompt_privacy_without_torch(monkeypatch)
    import decrypt_model_lira as DL
    import decrypt_model_privacy as D
    rng = np.random.default_rng(3)
    n, d, k = 3000, 16, 4
    y = rng.integers(0, k, n)
    F = rng.normal(size=(n, d)) + 1.5 * np.eye(k, d)[y]
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    monkeypatch.setitem(D.REGIMES, "tiny", (3, 150, True, False))
    out, sc, lab = DL.original_scores(F, y, k, 3, 150, True, False, 5)
    for name in D.R0_ATTACKS + D.R1_MODEL_ATTACKS + D.R1_MASK_ATTACKS:
        assert abs(D.auc(sc[name], lab) - out[name]) < 1e-12
    monkeypatch.setattr(DL, "N_SHADOW", 4)
    r = DL.run(F, y, k, "tiny", 5, n_perm=20)
    assert r["worst_R1_strong"] >= r["worst_R1"] - 1e-12
    assert r["worst_R0_strong"] >= r["worst_R1_strong"] - 1e-12


def test_leakage_posthoc_summary():
    import leakage_law_posthoc as P
    s = P.summarize([0.01, -0.03, 0.0])
    assert abs(s["mae"] - 0.04 / 3) < 1e-12 and s["safe_side_share"] == pytest.approx(2 / 3)
