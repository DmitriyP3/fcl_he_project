"""Shared-means exchange and the tracing attack on class sums (experiments/means_privacy.py)."""
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "experiments"))

import means_privacy as M  # noqa: E402


def _auc(score, lab):
    pos, neg = score[lab == 1], score[lab == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def _data(rng, n, d, K, mus):
    y = rng.integers(0, K, n)
    X = mus[:, y].T + rng.normal(0, 1.0, (n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True), y


def _sums(X, y, K):
    Y = np.eye(K)[y]
    return X.T @ X, X.T @ Y, Y.sum(0)


def test_tracing_attack_finds_members_and_is_blind_without_them():
    rng = np.random.default_rng(0)
    d, K = 64, 3
    mus = rng.normal(0, 0.6, (d, K))
    Xm, ym = _data(rng, 60, d, K, mus)          # members: in the last-task sum
    Xn, yn = _data(rng, 60, d, K, mus)          # non-members
    Xr, yr = _data(rng, 600, d, K, mus)         # earlier tasks: the reference
    Xa, ya = _data(rng, 300, d, K, mus)         # the attacker's own images
    _, C_l, N_l = _sums(Xm, ym, K)
    _, C_r, N_r = _sums(Xr, yr, K)
    G_a, C_a, N_a = _sums(Xa, ya, K)
    Fc, yc = np.concatenate([Xm, Xn]), np.concatenate([ym, yn])
    lab = np.r_[np.ones(60), np.zeros(60)].astype(int)
    S = M.within_cov(G_a, C_a, N_a, 0.5)
    z = M.tracing_scores(Fc, yc, C_l / N_l, N_l, C_r / N_r, N_r, S)
    assert _auc(z, lab) > 0.75
    # the same attack against a last-task sum that holds none of the candidates is at chance
    Xo, yo = _data(rng, 60, d, K, mus)
    _, C_o, N_o = _sums(Xo, yo, K)
    z0 = M.tracing_scores(Fc, yc, C_o / N_o, N_o, C_r / N_r, N_r, S)
    assert abs(_auc(z0, lab) - 0.5) < 0.12
    # enough noise on the sums hides the members: with few classes the noise of a class mean is shared by all its
    # candidates, so a single draw scatters widely; the mean over many draws is at chance
    an = [_auc(M.tracing_scores(Fc, yc, (C_l + rng.normal(0, 30.0, C_l.shape)) / N_l, N_l, C_r / N_r, N_r, S), lab)
          for _ in range(40)]
    assert abs(np.mean(an) - 0.5) < 0.04


def test_shared_means_beta_zero_is_working_alone_and_unreliable_classes_are_ignored():
    rng = np.random.default_rng(1)
    d, K = 16, 3
    mus = rng.normal(0, 0.8, (d, K))
    Xo, yo = _data(rng, 90, d, K, mus)
    G_o, C_o, N_o = _sums(Xo, yo, K)
    C_x, N_x = rng.normal(0, 5.0, (d, K)), np.array([200.0, 0.4, 150.0])     # class 1: unreliable count
    W0, b0 = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, 0.0)
    Wa, ba = M.lda_from(M.within_cov(G_o, C_o, N_o, 0.1), C_o, N_o)
    assert np.allclose(W0, Wa) and np.allclose(b0, ba)
    W1, _ = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, 1.0, n_min=3.0)
    Wo1, _ = M.shared_means_lda(G_o, C_o, N_o, np.zeros_like(C_x), N_x, 1.0, n_min=3.0)
    # class 1 takes no part of the others' sum (its count is below n_min), so its weights come from own data only
    mu_own = C_o[:, 1] / N_o[1]
    assert np.allclose(np.linalg.solve(M.within_cov(G_o, C_o, N_o, 0.1), mu_own), W1[:, 1])
    assert not np.allclose(W1[:, 0], Wo1[:, 0])


def test_choose_beta_prefers_helpful_others_and_refuses_harmful_ones():
    rng = np.random.default_rng(2)
    d, K = 16, 3
    mus = rng.normal(0, 0.5, (d, K))
    Xo, yo = _data(rng, 30, d, K, mus)         # a small clinic
    Xx, yx = _data(rng, 3000, d, K, mus)       # many others, same distribution
    Xv, yv = _data(rng, 400, d, K, mus)
    G_o, C_o, N_o = _sums(Xo, yo, K)
    _, C_x, N_x = _sums(Xx, yx, K)
    assert M.choose_beta(G_o, C_o, N_o, C_x, N_x, Xv, yv) > 0
    C_bad = -C_x                                 # the others' means point the wrong way
    assert M.choose_beta(G_o, C_o, N_o, C_bad, N_x, Xv, yv) == 0.0


def test_subspace_release_matches_full_release_with_the_whole_space_and_alone_with_beta_zero():
    rng = np.random.default_rng(3)
    d, K = 12, 3
    mus = rng.normal(0, 0.8, (d, K))
    Xo, yo = _data(rng, 60, d, K, mus)
    Xx, yx = _data(rng, 600, d, K, mus)
    G_o, C_o, N_o = _sums(Xo, yo, K)
    _, C_x, N_x = _sums(Xx, yx, K)
    V = np.linalg.qr(rng.normal(size=(d, d)))[0]
    for beta in (0.0, 0.5, 1.0):
        W1, b1 = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, beta)
        W2, b2 = M.subspace_means_lda(G_o, C_o, N_o, V.T @ C_x, N_x, V, beta)
        assert np.allclose(W1, W2) and np.allclose(b1, b2)
    Vk = V[:, :4]
    W0, b0 = M.subspace_means_lda(G_o, C_o, N_o, Vk.T @ C_x, N_x, Vk, 0.0)
    Wa, ba = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, 0.0)
    assert np.allclose(W0, Wa) and np.allclose(b0, ba)
    # outside span(Vk) the means are the clinic's own
    W5, _ = M.subspace_means_lda(G_o, C_o, N_o, Vk.T @ C_x, N_x, Vk, 1.0)
    mu5 = M.within_cov(G_o, C_o, N_o, 0.1) @ W5
    out = np.eye(d) - Vk @ Vk.T
    assert np.allclose(out @ mu5, out @ (C_o / N_o))


def test_noisy_sym_is_symmetric_and_budget_split_spends_exactly_the_budget():
    import confirm_means_dp as CD

    from core.dp_accountant import epsilon_composed, noise_for_epsilon
    E = M.noisy_sym(np.zeros((5, 5)), 1.0, np.random.default_rng(0))
    assert np.allclose(E, E.T) and np.abs(E).sum() > 0
    for eps in (1.0, 2.0, 4.0):
        z = noise_for_epsilon(1.0, 1, CD.DELTA, eps)
        for sp in ("s384", "c384", "c384k32"):
            mech = [(1.0, s, 1) for s in CD.budget(z, sp) if np.isfinite(s)]
            assert abs(epsilon_composed(mech, CD.DELTA)[0] - eps) < 1e-3
        s_c, _, _, _ = CD.budget(z, "d384")
        assert abs(epsilon_composed([(1.0, s_c / np.sqrt(2.0), 1)], CD.DELTA)[0] - eps) < 1e-3


def test_inverse_variance_means_pool_without_noise_and_fall_back_to_own_under_huge_noise():
    rng = np.random.default_rng(4)
    d, K = 10, 3
    mus = rng.normal(0, 0.8, (d, K))
    Xo, yo = _data(rng, 60, d, K, mus)
    Xx, yx = _data(rng, 900, d, K, mus)
    G_o, C_o, N_o = _sums(Xo, yo, K)
    _, C_x, N_x = _sums(Xx, yx, K)
    W1, b1 = M.iv_means_lda(G_o, C_o, N_o, C_x, N_x, 0.0)
    W2, b2 = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, 1.0)
    assert np.allclose(W1, W2) and np.allclose(b1, b2)
    W3, b3 = M.iv_means_lda(G_o, C_o, N_o, C_x + rng.normal(0, 1e6, C_x.shape), N_x, 1e6)
    W4, b4 = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, 0.0)
    assert np.allclose(W3, W4, atol=1e-4) and np.allclose(b3, b4, atol=1e-4)
    # a class the clinic lacks is taken from the others whatever the noise
    C_o2, N_o2 = C_o.copy(), N_o.copy()
    C_o2[:, 2], N_o2[2] = 0.0, 0.0
    W5, b5 = M.iv_means_lda(G_o, C_o2, N_o2, C_x, N_x, 5.0)
    assert np.isfinite(b5[2])


def test_fast_statistics_equal_the_preregistered_script(tmp_path):
    """experiments/means_dp_stats_fast.py gives the output of experiments/means_dp_stats.py (same draws)."""
    import json
    import subprocess

    rng = np.random.default_rng(5)
    arrs, summ = {}, {"per_setting": {}}
    for ds in ("tissue", "organc"):
        for reg in ("n150_noniid_c30", "n150_noniid_c50"):
            name = f"{ds}_{reg}"
            att = {"auc_runs": [], "tpr1_runs": [], "runs_p_below_005": 0, "runs": 3}
            for seed in (1, 2, 3):
                n = 90
                seg = np.sort(rng.integers(0, 6, n))
                arrs[f"{name}|{seed}|seg"] = np.unique(seg, return_inverse=True)[1]
                arrs[f"{name}|{seed}|rows"] = rng.integers(0, 40, n)
                for v in ("alone", "means", "dp1_iv", "dp2_iv"):
                    arrs[f"{name}|{seed}|c384|{v}"] = rng.random(n) < (0.5 + 0.1 * (v != "alone"))
                att["auc_runs"].append(float(0.5 + 0.02 * rng.random()))
                att["tpr1_runs"].append(0.01)
            summ["per_setting"][name] = {"c384": {"attack": {"1": att, "2": att}}}
    np.savez(tmp_path / "r.npz", **arrs)
    (tmp_path / "s.json").write_text(json.dumps(summ))
    outs = []
    for script in ("means_dp_stats.py", "means_dp_stats_fast.py"):
        out = tmp_path / (script + ".json")
        subprocess.run([sys.executable, os.path.join(_ROOT, "experiments", script), "--runs", str(tmp_path / "r.npz"),
                        "--summary", str(tmp_path / "s.json"), "--n-boot", "60", "--out", str(out)], check=True,
                       capture_output=True)
        outs.append(json.loads(out.read_text()))

    def flat(x):
        if isinstance(x, dict):
            return [v for k in sorted(x) for v in flat(x[k])]
        if isinstance(x, list):
            return [v for y in x for v in flat(y)]
        return [x]
    a, b = flat(outs[0]), flat(outs[1])
    assert len(a) == len(b) and len(a) > 50
    for x, y in zip(a, b):
        assert (abs(x - y) < 1e-12) if isinstance(x, float) else x == y
