"""Attack suite (experiments/attack_suite.py): the algebra the attacks rely on, on synthetic features."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import attack_suite as A  # noqa: E402
import decrypt_model_privacy as D  # noqa: E402

from core.analytic import lda_weights  # noqa: E402


def _feats(n, d, K, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    F = rng.normal(size=(K, d))[y] * 0.6 + rng.normal(size=(n, d))
    return F / np.linalg.norm(F, axis=1, keepdims=True), y


def test_swap_update_matches_the_direct_lda():
    d, K = 24, 4
    F, y = _feats(400, d, K)
    idx = np.arange(300)
    G, C, N = D.sums(F[idx], y[idx], K)
    mu, Ci, beta, ok = A._lda_inv(G, C, N)
    W, b = lda_weights(G, C, N, shrink=D.SHRINK)
    assert np.allclose(Ci @ mu, W)
    k = int(y[0])
    z = F[idx[y[idx] == k][0]]
    X = F[300:][y[300:] == k][:6]
    nn = N[ok].sum() - ok.sum()
    L = A._in_logits(Ci, mu, beta, ok, N, X, k, z, D.SHRINK / (d * nn))
    L0 = A._in_logits(Ci, mu, beta, ok, N, X, k, z)
    for j, x in enumerate(X):
        G2 = G + np.outer(x, x) - np.outer(z, z)
        C2 = C.copy()
        C2[:, k] += x - z
        W2, b2 = lda_weights(G2, C2, N, shrink=D.SHRINK)
        ref = x @ W2 + b2
        # exact up to the second-order term of the trace change; the first-order correction must help
        assert np.abs(L[j] - ref).max() <= 1e-3 * np.abs(ref).max()
        assert np.abs(L[j] - ref).max() <= np.abs(L0[j] - ref).max() + 1e-12


def _ctx(seed=3):
    d, K = 32, 4
    F, y = _feats(3000, d, K, seed)
    old = dict(D.REGIMES)
    D.REGIMES["_toy"] = (3, 150, False, False)
    try:
        ctx = A.context(F, y, K, "_toy", seed)
    finally:
        D.REGIMES.clear()
        D.REGIMES.update(old)
    return ctx


def test_two_sided_release_is_the_lda_and_hides_nothing_it_should_not_need():
    ctx = _ctx()
    for v, tr in zip(ctx["view"], ctx["truth"]):
        W, b = lda_weights(tr["G"], tr["C"], v["N"], shrink=D.SHRINK)
        assert np.allclose(v["W"], W)
        # V^T V = C^T C and the K x K product C^T A^-1 C are what the extra attacks use
        assert np.allclose(v["V"].T @ v["V"], tr["C"].T @ tr["C"])
        assert np.allclose(v["K1"], tr["C"].T @ np.linalg.solve(tr["A"], tr["C"]))


def test_class_sums_are_exact_in_the_span_of_w1_and_have_the_released_norms():
    ctx = _ctx()
    for t in range(3):
        Cc = A._class_mean_estimates(ctx, t)
        tr, v = ctx["truth"][t], ctx["view"][t]
        ok = v["N"] > 0.5
        Wk = v["W1C"][:, ok]
        P = Wk @ np.linalg.solve(Wk.T @ Wk, Wk.T)
        assert np.allclose(P @ Cc[:, ok], P @ tr["C"][:, ok], atol=1e-8)
        assert np.allclose(np.linalg.norm(Cc[:, ok], axis=0), np.linalg.norm(tr["C"][:, ok], axis=0))


def test_restricted_forms_equal_the_true_quadratic_forms():
    ctx = _ctx()
    v, tr = ctx["view"][2], ctx["truth"][2]
    ev, E = np.linalg.eigh(v["M"] @ v["M"].T)
    lam = np.sqrt(ev)
    Gm = E.T @ v["V"]
    assert np.allclose(np.sort(lam), np.linalg.eigvalsh(tr["A"]))
    al = np.random.default_rng(0).normal(size=v["W1C"].shape[1])
    x = v["W1C"] @ al
    for f in (lambda l_: 1.0 / l_, lambda l_: 1.0 / l_ ** 2):
        Q = Gm.T @ (Gm * (f(lam) / lam ** 2)[:, None])
        ew, U = np.linalg.eigh(tr["A"])
        true = x @ (U * f(ew)[None]) @ U.T @ x
        assert np.isclose(al @ Q @ al, true, rtol=1e-6)
