"""core/sumcheck.py: statistics of real labelled unit-norm features pass (with and without DP noise, poisoned labels
included); a C inflated relative to G and the declared count fails."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.analytic import SENSITIVITY, client_stats, feature_map  # noqa: E402
from core.dp_accountant import noise_for_epsilon  # noqa: E402
from core.sumcheck import check_sum  # noqa: E402

D, K = 24, 4


def _data(seed, n, shift=0):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(0).normal(size=(K, D))
    y = rng.integers(0, K, n)
    return feature_map(centers[y] + 0.8 * rng.normal(size=(n, D))), (y + shift) % K


def _noise(rng, sigma):
    E = np.triu(rng.normal(0.0, sigma, (D, D)), 1) / np.sqrt(2)
    return E + E.T + np.diag(rng.normal(0.0, sigma, D)), rng.normal(0.0, sigma, (D, K))


def test_honest_and_label_flipped_sums_pass():
    for n in (10, 24, 300):                   # fewer, as many and more images than the dimension
        for shift in (0, 1):
            G, C = client_stats(*_data(n, n, shift), K)
            ok, info = check_sum(G, C, n)
            assert ok, info
            assert info["ratio_quad"] <= 1 + 1e-6
    G, C = client_stats(*_data(1, 10), K)       # N <= d: trace(C^T G^+ C) = N; the ridge 2 tol_e lowers it a little
    q = check_sum(G, C, 10)[1]["quad"]
    assert 10 - 0.05 < q <= 10 + 1e-9 and abs(check_sum(G, C, 10, psd=False)[1]["quad"] - 10) < 1e-3


def test_boosted_c_fails():
    for n in (10, 300):
        G, C = client_stats(*_data(n, n), K)
        for lam in (1.5, 2.0, 5.0):
            ok, info = check_sum(G, lam * C, n)
            assert not ok, (n, lam, info)
    # a boosted share of one clinic in a sum of three
    parts = [client_stats(*_data(s, 150), K) for s in range(3)]
    G = sum(p[0] for p in parts)
    C = sum(p[1] for p in parts[:2]) + 3.0 * parts[2][1]
    assert check_sum(G, sum(p[1] for p in parts), 450)[0]
    assert not check_sum(G, C, 450)[0]


def test_dp_noise_passes():
    rng = np.random.default_rng(5)
    sigma = noise_for_epsilon(1.0, 1, 1e-5, 1.0) * SENSITIVITY
    for _ in range(20):
        parts = [client_stats(*_data(int(rng.integers(1000)), 150), K) for _ in range(3)]
        G, C = sum(p[0] for p in parts), sum(p[1] for p in parts)
        for _ in range(3):
            dG, dC = _noise(rng, sigma)
            G, C = G + dG, C + dC
        ok, info = check_sum(G, C, 450, 3 * sigma ** 2)
        assert ok, info
