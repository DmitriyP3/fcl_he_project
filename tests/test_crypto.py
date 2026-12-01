"""CKKS aggregation; the server has no secret key."""
import numpy as np
import pytest

pytest.importorskip("tenseal")
from core.config import ExperimentConfig  # noqa: E402
from core.crypto import Aggregator  # noqa: E402


@pytest.fixture(scope="module")
def ckks():
    return Aggregator(ExperimentConfig(), mode="ckks")


def test_encrypted_average_matches_plain_average(ckks):
    rng = np.random.default_rng(1)
    updates = [rng.normal(0, 0.01, ExperimentConfig().pool.total_floats) for _ in range(3)]
    result = ckks.aggregate(updates)
    assert ckks.backend_name() == "ckks-tenseal"
    np.testing.assert_allclose(result, np.mean(updates, axis=0), atol=1e-6)


def test_server_has_no_secret_key(ckks):
    assert ckks.server_has_secret_key() is False


def test_pool_fits_in_three_ciphertexts(ckks):
    # profile v1: 11 520 pool values at 4096 slots per ciphertext -> 3 ciphertexts; profile v2 (384-d
    # features): 23 040 values -> 6; in general ceil(values / 4096)
    rng = np.random.default_rng(2)
    n = ExperimentConfig().pool.total_floats
    ckks.aggregate([rng.normal(size=n) for _ in range(3)])
    assert ckks.stats.ciphertexts_per_client_per_round == -(-n // 4096)
    if n == 11_520:
        assert ckks.stats.ciphertexts_per_client_per_round == 3
