"""Second-moment tracing (experiments/gram_tracing.py) on synthetic Gaussian features."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import gram_tracing as GT  # noqa: E402
import leakage_law as LL  # noqa: E402


def _gauss(rng, m, d=40):
    return rng.normal(size=(m, d)) * np.linspace(0.3, 1.5, d)


def test_range_test_is_exact_below_dimension():
    """With fewer images than dimensions a member lies in the span of G = H^T H, a non-member does not."""
    rng = np.random.default_rng(0)
    H, N = _gauss(rng, 30), _gauss(rng, 30)
    G = H.T @ H + 0.5 * np.eye(40)                 # a known ridge is subtracted first
    ev, E = np.linalg.eigh(G - 0.5 * np.eye(40))
    Q = E[:, ev > 1e-9 * ev.max()]
    X = np.vstack([H, N])
    r = X - (X @ Q) @ Q.T
    s = -np.sum(r * r, 1) / np.sum(X * X, 1)
    assert LL.auc(s, np.r_[np.ones(30), np.zeros(30)].astype(int)) == 1.0


def test_calibration_strengthens_the_leverage_attack():
    rng = np.random.default_rng(1)
    pub, pool = _gauss(rng, 3000), _gauss(rng, 3000)
    cal, raw = GT.measure(pub, pool, 800, 1e-4, rng, n_eval=300)
    assert cal > raw + 0.1


def test_predictor_matches_attack_on_gaussian_data():
    """eta is ~1 for Gaussian rows, and PG is close to the measured calibrated attack."""
    rng = np.random.default_rng(2)
    pub, pool = _gauss(rng, 3000), _gauss(rng, 6000)
    eta = GT.eta_estimate(pub, 1e-4)
    assert 0.6 < eta < 1.6
    for n in (400, 1600):
        meas = np.mean([GT.measure(pub, pool, n, 1e-4, np.random.default_rng([3, n, k]), n_eval=400)[0]
                        for k in range(3)])
        assert abs(GT.pg_predict(pub, n, 1e-4, eta) - meas) < 0.04


def test_more_reference_images_predict_more_leakage():
    rng = np.random.default_rng(4)
    pub = _gauss(rng, 3000)
    a = GT.pg_predict(pub, 2000, 1e-4, 1.0)
    b = GT.pg_predict(pub, 2000, 1e-4, 1.0, np.inf)
    assert b > a > 0.5
