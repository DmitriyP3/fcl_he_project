"""Gradient head with classifier alignment (core/align.py)."""
import numpy as np
import pytest

from core.align import run_aligned_fcl
from core.config import ExperimentConfig, TrainConfig
from tests.test_analytic import _clinics


def _cfg(crypto="plaintext", rounds=6):
    cfg = ExperimentConfig(seed=1, n_tasks=3, protocol="cil", crypto_mode=crypto)
    cfg.train = TrainConfig(lr=0.03, rounds_per_task=rounds, batches_per_round=5, batch_size=32)
    return cfg


def test_alignment_removes_forgetting_of_the_head():
    cd = _clinics()
    plain = run_aligned_fcl(_cfg(), cd, mode="local", align=False)
    aligned = run_aligned_fcl(_cfg(), cd, mode="local", align=True)
    assert aligned["FAA"] > plain["FAA"] + 0.1
    assert aligned["Forgetting"] < plain["Forgetting"]


def test_runs_are_reproducible_and_exchange_is_counted():
    cd = _clinics()
    a = run_aligned_fcl(_cfg(), cd, mode="fed")
    b = run_aligned_fcl(_cfg(), cd, mode="fed")
    np.testing.assert_array_equal(a["W_final"][0], b["W_final"][0])
    # 3 tasks x (6 training + 6 alignment rounds); all clinics end with the same head
    assert a["exchanges"] == 36 and a["head_floats"] == 6 * 24 + 6
    np.testing.assert_allclose(a["W_final"][0], a["W_final"][2], atol=1e-12)
    assert run_aligned_fcl(_cfg(), cd, mode="local")["exchanges"] == 0


def test_encrypted_head_exchange_matches_plaintext():
    pytest.importorskip("tenseal")
    cd = _clinics()
    p = run_aligned_fcl(_cfg(rounds=2), cd, mode="fed")
    c = run_aligned_fcl(_cfg("ckks", rounds=2), cd, mode="fed")
    assert c["server_has_secret_key"] is False
    assert abs(c["FAA"] - p["FAA"]) < 0.02
    assert np.abs(c["W_final"][0] - p["W_final"][0]).max() < 1e-3
