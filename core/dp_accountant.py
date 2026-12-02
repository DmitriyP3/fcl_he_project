"""(eps, delta) accounting for the Poisson-subsampled Gaussian mechanism.

RDP of the sampled Gaussian mechanism at integer orders (Mironov, Talwar,
Zhang, 2019), converted to (eps, delta) with the tighter bound of Balle et
al. (2020), as in Google's dp_accounting.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

DEFAULT_ORDERS = list(range(2, 257)) + [300, 400, 512, 768, 1024]


def _logsumexp(v: np.ndarray) -> float:
    m = float(np.max(v))
    return m + math.log(float(np.sum(np.exp(v - m))))


def rdp_sampled_gaussian(q: float, z: float, alpha: int) -> float:
    """RDP of one step at integer order alpha >= 2."""
    if z <= 0:
        return math.inf
    if q <= 0:
        return 0.0
    if q >= 1.0:
        return alpha / (2.0 * z * z)
    i = np.arange(alpha + 1, dtype=np.float64)
    log_binom = (math.lgamma(alpha + 1)
                 - np.array([math.lgamma(k + 1) for k in i])
                 - np.array([math.lgamma(alpha - k + 1) for k in i]))
    log_terms = (log_binom + i * math.log(q) + (alpha - i) * math.log1p(-q)
                 + (i * i - i) / (2.0 * z * z))
    return _logsumexp(log_terms) / (alpha - 1)


def epsilon(q: float, z: float, steps: int, delta: float,
            orders: Iterable[int] = DEFAULT_ORDERS) -> tuple[float, int]:
    """eps after `steps` steps; returns (eps, best order)."""
    if steps <= 0:
        return 0.0, 0
    if z <= 0:
        return math.inf, 0
    best, best_a = math.inf, 0
    for a in orders:
        rdp = steps * rdp_sampled_gaussian(q, z, a)
        eps = (rdp + math.log1p(-1.0 / a)
               - (math.log(delta) + math.log(a)) / (a - 1))
        if eps < best:
            best, best_a = eps, a
    return max(0.0, best), best_a


def noise_for_epsilon(q: float, steps: int, delta: float, target_eps: float,
                      lo: float = 0.3, hi: float = 50.0) -> float:
    """Smallest noise multiplier z with eps <= target_eps (bisection)."""
    if epsilon(q, hi, steps, delta)[0] > target_eps:
        return math.inf
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if epsilon(q, mid, steps, delta)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def epsilon_composed(mechanisms, delta: float, orders: Iterable[int] = DEFAULT_ORDERS) -> tuple[float, int]:
    """eps of a sequence of mechanisms applied to the same image: mechanisms = [(q, z, steps), ...]
    (a plain Gaussian release is (1.0, z, 1)); RDP adds up order by order."""
    best, best_a = math.inf, 0
    for a in orders:
        rdp = sum(steps * rdp_sampled_gaussian(q, z, a) for q, z, steps in mechanisms if steps > 0 and z > 0)
        if any(z <= 0 and steps > 0 for _, z, steps in mechanisms):
            return math.inf, 0
        eps = rdp + math.log1p(-1.0 / a) - (math.log(delta) + math.log(a)) / (a - 1)
        if eps < best:
            best, best_a = eps, a
    return max(0.0, best), best_a


def noise_for_epsilon_after(prior, q: float, steps: int, delta: float, target_eps: float,
                            lo: float = 0.3, hi: float = 50.0) -> float:
    """Smallest noise multiplier z of `steps` subsampled Gaussian steps such that together with the
    mechanisms `prior` (as in epsilon_composed) the total is at most target_eps."""
    if epsilon_composed(list(prior) + [(q, hi, steps)], delta)[0] > target_eps:
        return math.inf
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if epsilon_composed(list(prior) + [(q, mid, steps)], delta)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi
