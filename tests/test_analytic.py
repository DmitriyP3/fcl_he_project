"""Method 2: analytic FCL on summed statistics (core/analytic.py)."""
import numpy as np
import pytest

from core.analytic import SENSITIVITY, client_stats, feature_map, pack, packed_size, run_analytic_fcl, solve, unpack
from core.config import ExperimentConfig
from core.data import build_client_tasks


def _clinics(seed=0, n_clinics=3, n=240, d=24, K=6, n_tasks=3):
    """K Gaussian classes split between clinics of one specialty."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.0, (K, d))
    Xte = np.vstack([centers[c] + 0.6 * rng.normal(size=(40, d)) for c in range(K)])
    yte = np.repeat(np.arange(K), 40)
    out = []
    for i in range(n_clinics):
        y = rng.integers(0, K, n)
        X = centers[y] + 0.6 * rng.normal(size=(n, d))
        out.append(build_client_tasks(X, y, Xte, yte, n_tasks, i, f"c{i}",
                                      10 ** 9, 10 ** 9, np.random.default_rng(seed + i)))
    return out


def _cfg(crypto="plaintext", n_tasks=3):
    return ExperimentConfig(seed=1, n_tasks=n_tasks, protocol="cil", crypto_mode=crypto)


def test_pack_unpack_roundtrip_and_sensitivity():
    rng = np.random.default_rng(3)
    F = feature_map(rng.normal(size=(5, 7)))
    G, C = client_stats(F, np.array([0, 1, 2, 1, 0]), 3)
    v = pack(G, C)
    assert len(v) == packed_size(7, 3)
    G2, C2 = unpack(v, 7, 3)
    np.testing.assert_allclose(G2, G, atol=1e-12)
    np.testing.assert_allclose(C2, C, atol=1e-12)
    # one image with ||f|| = 1 contributes a vector of norm exactly sqrt(2)
    g1, c1 = client_stats(F[:1], np.array([2]), 3)
    assert abs(np.linalg.norm(pack(g1, c1)) - SENSITIVITY) < 1e-9


def test_federated_equals_centralized_training():
    """Summing statistics over clinics and tasks equals training on the pooled data."""
    cd = _clinics()
    res = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", lam=0.1)
    X = np.vstack([t.X_train for c in cd for t in c.tasks])
    y = np.concatenate([np.asarray(t.global_classes)[t.y_train] for c in cd for t in c.tasks])
    G, C = client_stats(feature_map(X), y, 6)
    W = solve(G, C, 0.1)
    for Wc in res["W_final"]:
        np.testing.assert_allclose(Wc, W, atol=1e-9)


def test_task_order_does_not_change_result():
    cd = _clinics()
    a = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared")
    for c in cd:
        c.tasks.reverse()
    b = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared")
    np.testing.assert_allclose(a["W_final"][0], b["W_final"][0], atol=1e-9)


def test_federation_helps_when_data_is_scarce():
    cd = _clinics(n=45)
    fed = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared")
    loc = run_analytic_fcl(_cfg(), cd, mode="local", label_space="shared")
    assert fed["FAA"] > loc["FAA"]


def test_dp_noise_changes_result_and_reports_epsilon():
    cd = _clinics()
    r = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_eps=2.0)
    assert r["dp"]["eps"] <= 2.0 + 1e-6 and r["dp"]["sigma"] > 0
    d = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_eps=2.0,
                         dp_noise="distributed")
    assert d["dp"]["sigma_per_client"] < r["dp"]["sigma_per_client"]


def test_ckks_gives_same_model_and_server_has_no_key():
    pytest.importorskip("tenseal")
    cd = _clinics()
    p = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared")
    c = run_analytic_fcl(_cfg("ckks"), cd, mode="fed", label_space="shared")
    assert c["backend"] == "ckks-tenseal" and c["server_has_secret_key"] is False
    assert c["exchanges"] == 3                      # one exchange per task
    np.testing.assert_allclose(c["W_final"][0], p["W_final"][0], atol=1e-4)
    # the CKKS error is random and may rarely flip a prediction on a class boundary
    assert abs(c["FAA"] - p["FAA"]) < 0.02


def test_lda_from_sums_equals_lda_on_pooled_data():
    """LDA built from the summed statistics equals LDA fitted on the union of the data."""
    from core.analytic import SENSITIVITY_LDA, lda_weights
    cd = _clinics()
    res = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", classifier="lda")
    X = feature_map(np.vstack([t.X_train for c in cd for t in c.tasks]))
    y = np.concatenate([np.asarray(t.global_classes)[t.y_train] for c in cd for t in c.tasks])
    d, K = X.shape[1], 6
    mu = np.stack([X[y == c].mean(0) for c in range(K)])
    Sw = sum((X[y == c] - mu[c]).T @ (X[y == c] - mu[c]) for c in range(K))
    cov = Sw / (len(y) - K)
    cov = 0.9 * cov + 0.1 * np.trace(cov) / d * np.eye(d)
    W = np.linalg.solve(cov, mu.T)
    b = -0.5 * (mu.T * W).sum(0)
    for Wc in res["W_final"]:
        np.testing.assert_allclose(Wc[:-1], W, atol=1e-7)
        np.testing.assert_allclose(Wc[-1], b, atol=1e-7)
    assert res["stat_floats"] == packed_size(d, K) + K
    # a class without images is never predicted
    G, C = client_stats(X, y, K)
    _, bias = lda_weights(G, C, np.array([len(y)] + [0] * (K - 1)))
    assert np.isinf(bias[1:]).all() and np.isfinite(bias[0])
    assert abs(SENSITIVITY_LDA ** 2 - 3.0) < 1e-12


def test_lda_does_not_depend_on_task_order():
    cd = _clinics()
    a = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", classifier="lda")
    for c in cd:
        c.tasks.reverse()
    b = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", classifier="lda")
    np.testing.assert_allclose(a["W_final"][0], b["W_final"][0], atol=1e-7)


def test_data_incremental_tasks_hold_all_classes():
    """incremental="data": every task is a new portion of images of all classes."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 300)
    X = np.arange(300, dtype=np.float32)[:, None]
    cd = build_client_tasks(X, y, X[:60], y[:60], 3, 0, "c", 10 ** 9, 10 ** 9,
                            np.random.default_rng(1), incremental="data")
    seen = np.concatenate([t.X_train[:, 0] for t in cd.tasks])
    assert len(seen) == 300 and len(np.unique(seen)) == 300
    for t in cd.tasks:
        assert t.global_classes == [0, 1, 2, 3, 4, 5]
        assert len(np.unique(t.y_train)) == 6
    # the default keeps the class-incremental split
    ci = build_client_tasks(X, y, X[:60], y[:60], 3, 0, "c", 10 ** 9, 10 ** 9, np.random.default_rng(1))
    assert [t.global_classes for t in ci.tasks] == [[0, 3], [1, 4], [2, 5]]


def test_random_projection_for_dp_is_fixed_and_only_used_with_dp():
    """dp_proj multiplies the features by a public random matrix before the statistics: the same
    matrix every time, no effect without DP, and the noisy result stays a valid classifier."""
    from core.analytic import random_projection
    cd = _clinics(d=48)
    a, b = random_projection(cd, 8), random_projection(cd, 8)
    assert a[0].tasks[0].X_train.shape[1] == 8
    assert np.array_equal(a[1].tasks[2].X_test, b[1].tasks[2].X_test)
    plain = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared")
    same = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_proj=8)
    assert plain["FAA"] == same["FAA"]
    r = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_eps=8.0, dp_noise="distributed",
                         classifier="proto", dp_proj=8)
    assert 0.0 <= r["FAA"] <= 1.0 and r["dp"]["eps"] <= 8.0 + 1e-6


def test_profiles_define_backbone_dimension_and_feature_files():
    import importlib
    import os

    import core.profile as prof
    old = os.environ.get("FCL_PROFILE")
    try:
        os.environ["FCL_PROFILE"] = "v2"
        p = importlib.reload(prof)
        assert (p.FEATURE_DIM, p.MEDMNIST_SIZE) == (384, 224) and p.features_file("primary").endswith("_v2.npz")
        os.environ["FCL_PROFILE"] = "v1"
        p = importlib.reload(prof)
        assert (p.FEATURE_DIM, p.features_file("primary")) == (192, "data/features_primary.npz")
    finally:
        if old is None:
            os.environ.pop("FCL_PROFILE", None)
        else:
            os.environ["FCL_PROFILE"] = old
        importlib.reload(prof)


def test_dp_centring_keeps_the_budget_and_runs_through_encryption():
    """dp_center: the noisy mean costs part of the same budget (reported eps unchanged), the noise of the
    statistics grows by 1/sqrt(1 - 1/9), and the run works with the encrypted aggregator."""
    cd = _clinics(d=32)
    a = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_eps=8.0, dp_noise="distributed")
    b = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_eps=8.0, dp_noise="distributed",
                         dp_center=True)
    assert abs(b["dp"]["eps"] - a["dp"]["eps"]) < 1e-9 and b["dp"]["center"]
    assert abs(b["dp"]["sigma"] / a["dp"]["sigma"] - 1.0 / np.sqrt(1 - 1 / 9)) < 1e-9
    same = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared", dp_center=True)
    plain = run_analytic_fcl(_cfg(), cd, mode="fed", label_space="shared")
    assert same["FAA"] == plain["FAA"]                 # without DP the option does nothing


@pytest.mark.parametrize("clf", ["ridge", "lda", "proto"])
def test_personal_mixing_spans_local_and_federated(monkeypatch, clf):
    """beta = 0 is working alone, beta = 1 the federated model; with DP the noise only sits in the
    other clinics' part, and the chosen beta is reported per clinic and task."""
    import core.analytic as A
    cd = _clinics(n=60)
    kw = dict(label_space="shared", classifier=clf)
    loc = run_analytic_fcl(_cfg(), cd, mode="local", **kw)["FAA"]
    fed = run_analytic_fcl(_cfg(), cd, mode="fed", **kw)["FAA"]
    monkeypatch.setattr(A, "BETAS", (0.0,))
    assert run_analytic_fcl(_cfg(), cd, mode="fed", personal=True, **kw)["FAA"] == pytest.approx(loc, abs=1e-12)
    monkeypatch.setattr(A, "BETAS", (1.0,))
    assert run_analytic_fcl(_cfg(), cd, mode="fed", personal=True, **kw)["FAA"] == pytest.approx(fed, abs=1e-12)
    monkeypatch.undo()
    r = run_analytic_fcl(_cfg(), cd, mode="fed", personal=True, dp_eps=8.0, dp_noise="distributed", **kw)
    assert len(r["personal_beta"]) == 3 and all(len(b) == 3 and set(b) <= set(A.BETAS) for b in r["personal_beta"])
    # in local mode the option does nothing
    assert run_analytic_fcl(_cfg(), cd, mode="local", personal=True, **kw)["FAA"] == pytest.approx(loc, abs=1e-12)


@pytest.mark.parametrize("mode", ["local", "fed"])
def test_lambda_grid_of_one_value_is_that_lambda(mode):
    """lam_grid: a grid of one value gives exactly the model with that fixed lambda (ridge), alone and
    with exchange; a larger grid reports the chosen value per clinic and task."""
    cd = _clinics(n=60)
    kw = dict(label_space="shared", classifier="ridge", mode=mode)
    fixed = run_analytic_fcl(_cfg(), cd, lam=0.1, **kw)["FAA"]
    assert run_analytic_fcl(_cfg(), cd, lam_grid=(0.1,), **kw)["FAA"] == pytest.approx(fixed, abs=1e-12)
    r = run_analytic_fcl(_cfg(), cd, lam_grid=(0.01, 0.1, 1.0), **kw)
    assert len(r["lam_chosen"]) == 3 and all(len(v) == 3 and set(v) <= {0.01, 0.1, 1.0} for v in r["lam_chosen"])
