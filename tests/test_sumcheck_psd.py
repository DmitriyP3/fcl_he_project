"""core/sumcheck.check_sum after sum_check amendment 3: G must be positive semidefinite, the quadratic form uses
G + 2 tol_e I. An indefinite G of the right trace no longer lowers trace(C^T G^+ C) past the check; honest sums pass,
also with fewer images than dimensions and absolute noise."""
import numpy as np

from core.sumcheck import check_sum

D, K = 24, 4


def _stats(rng, n, flip=False):
    F = rng.normal(size=(n, D)) + 2.0 * rng.normal(size=(1, D))
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    y = rng.integers(0, K, n)
    if flip:
        y = (y + 1) % K
    return F.T @ F, F.T @ np.eye(K)[y]


def _indef(Ga, Ca, s):
    """the attacker's G' = G_a + s n_a (P/r - Q/(d-r)): trace kept, mass into the span of its C, negative outside"""
    U, sv, _ = np.linalg.svd(Ca, full_matrices=False)
    U = U[:, sv > 1e-9 * sv.max()]
    r = U.shape[1]
    P = U @ U.T
    n = np.trace(Ga)
    return Ga + s * n * (P / r - (np.eye(D) - P) / (D - r))


def test_indefinite_G_with_boosted_C_is_refused_but_passed_the_old_check():
    rng = np.random.default_rng(7)
    passed_old = 0
    for _ in range(20):
        honest = [_stats(rng, 30) for _ in range(2)]
        Ga, Cf = _stats(rng, 30, flip=True)
        G = sum(h[0] for h in honest) + _indef(Ga, 2 * Cf, 2.0)
        C = sum(h[1] for h in honest) + 2 * Cf
        ok, info = check_sum(G, C, 90)
        assert not ok and not info["psd_ok"] and info["lambda_min"] < 0
        passed_old += check_sum(G, C, 90, psd=False)[0]
    assert passed_old > 0          # the attack the review found: the old check let some of these through


def test_honest_sums_pass_including_fewer_images_than_dimensions_with_absolute_noise():
    rng = np.random.default_rng(8)
    for n in (5, 7, 300):            # 3 x 5 and 3 x 7 images < D = 24: G singular
        for _ in range(10):
            st = [_stats(rng, n) for _ in range(3)]
            G, C = sum(s[0] for s in st), sum(s[1] for s in st)
            assert check_sum(G, C, 3 * n)[0]
            E = rng.normal(0, 1e-6, (D, D))
            G2 = G + (E + E.T) / np.sqrt(2)
            C2 = C + rng.normal(0, 1e-6, C.shape)
            ok, info = check_sum(G2, C2, 3 * n)
            assert ok, info


def test_old_check_is_kept_exactly_with_psd_false():
    rng = np.random.default_rng(9)
    st = [_stats(rng, 40) for _ in range(3)]
    G, C = sum(s[0] for s in st), sum(s[1] for s in st)
    ok, info = check_sum(G, C, 120, psd=False)
    assert ok and info["eps"] == 1e-9 * 120


def test_boosts_still_refused():
    rng = np.random.default_rng(10)
    for b in (2.0, 3.0):              # 3 x 6 images < D: with far more images than D a 2x boost can pass (reported)
        honest = [_stats(rng, 6) for _ in range(2)]
        Ga, Cf = _stats(rng, 6, flip=True)
        G = sum(h[0] for h in honest) + Ga
        C = sum(h[1] for h in honest) + b * Cf
        assert not check_sum(G, C, 18)[0]
