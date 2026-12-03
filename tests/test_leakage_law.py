"""Leakage predictors of experiments/leakage_law.py on synthetic Gaussian features."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import leakage_law as LL  # noqa: E402


def _gauss(rng, m, d=40):
    scale = np.linspace(0.3, 1.5, d)
    return rng.normal(size=(m, d)) * scale


def test_det_equiv_matches_monte_carlo():
    rng = np.random.default_rng(0)
    d, n, z = 40, 80, 0.05
    pop = _gauss(rng, 20000, d)
    S = pop.T @ pop / len(pop)
    ev, U = np.linalg.eigh(S)
    draws = (_gauss(rng, n, d) for _ in range(400))
    mc = np.mean([np.linalg.inv((X.T @ X) / n + z * np.eye(d)) for X in draws], axis=0)
    de = LL.det_equiv(ev, U, n, z)
    naive = np.linalg.inv(S + z * np.eye(d))
    assert abs(np.trace(de) - np.trace(mc)) / np.trace(mc) < 0.05
    assert abs(np.trace(naive) - np.trace(mc)) / np.trace(mc) > 0.2      # the finite-n correction matters here


def test_plugin_predicts_leverage_attack():
    """P3 keeps the fluctuation of the inverse Gram and is close in the proportional regime (d/n = 0.1-0.4);
    P2 (deterministic equivalent) overpredicts there a little, as on real features at small n."""
    rng = np.random.default_rng(1)
    pub = _gauss(rng, 3000)
    for n, lam in ((100, 1.0), (400, 0.1)):
        draws = [_gauss(rng, n + min(n, LL.MAX_EVAL) + 10) for _ in range(10)]
        meas = np.mean([LL.measure_gram(X, n, lam, rng) for X in draws])
        assert abs(meas - LL.p3_gram(pub, pub[:1000], n, lam)) < 0.03
        assert -0.01 < LL.p2_gram(pub, pub[:1000], n, lam) - meas < 0.06


def test_means_predictor():
    rng = np.random.default_rng(2)
    pub = _gauss(rng, 600)
    Sc = np.cov(pub.T)
    n, nref = 50, 500
    meas = np.mean([LL.measure_means(_gauss(rng, n + n + nref + 10), n, nref, rng) for _ in range(40)])
    assert abs(meas - LL.pm_means(Sc, n, nref)) < 0.03
