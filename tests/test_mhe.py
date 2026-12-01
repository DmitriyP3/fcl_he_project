"""Threshold CKKS (core/mhe.py and the Go program in mhe/); skipped if mhe is not built."""
import numpy as np
import pytest

from core import mhe
from core.analytic import run_analytic_fcl
from core.config import ExperimentConfig
from tests.test_analytic import _clinics

pytestmark = pytest.mark.skipif(not mhe.available(),
                                reason="mhe is not built (python scripts/build_mhe.py)")


def test_threshold_sum_is_exact_and_needs_all_shares():
    agg = mhe.ThresholdAggregator(3)
    try:
        rng = np.random.default_rng(0)
        ups = [rng.normal(0, 100, 9000) for _ in range(3)]
        mean = agg.aggregate(ups)
        np.testing.assert_allclose(mean, np.mean(ups, axis=0), atol=1e-6)
        assert agg.server_has_secret_key() is False
        assert agg.stats.ciphertexts_per_client_per_round == 3
        # two shares out of three give noise, not the sum
        part = agg.partial_decrypt(2)
        total = np.sum(ups, axis=0)
        # correlation of a random vector of length m is ~N(0, 1/m)
        assert abs(np.corrcoef(part, total)[0, 1]) < 5 / np.sqrt(len(total))
        assert np.abs(part - total).max() > 1e6 * np.abs(total).max()
    finally:
        agg.close()


def test_unsupported_noise_level_is_rejected():
    with pytest.raises(RuntimeError):
        mhe.ThresholdAggregator(3, log_smudge=60)


def test_method2_under_threshold_ckks_equals_plaintext():
    cd = _clinics()
    plain = run_analytic_fcl(ExperimentConfig(seed=1, n_tasks=3, protocol="cil"), cd,
                             mode="fed", label_space="shared")
    thr = run_analytic_fcl(ExperimentConfig(seed=1, n_tasks=3, protocol="cil",
                                            crypto_mode="threshold"), cd,
                           mode="fed", label_space="shared")
    assert thr["backend"] == "threshold-ckks-lattigo" and thr["server_has_secret_key"] is False
    assert thr["threshold"]["partial_corr"] < thr["threshold"]["partial_corr_bound"]
    assert thr["threshold"]["partial_rel_err"] > 1e6
    np.testing.assert_allclose(thr["W_final"][0], plain["W_final"][0], atol=1e-5)
    assert thr["FAA"] == plain["FAA"]


def test_signed_updates_reject_substitution_replay_and_a_wrong_sum():
    """Method 1 in threshold mode signs every update for (clinic, round); the clinics check the
    signatures and the server's sum before they issue decryption shares."""
    import shutil
    agg = mhe.ThresholdAggregator(3, sign=True)
    try:
        rng = np.random.default_rng(1)
        ups = [rng.normal(0, 1, 5000) for _ in range(3)]
        np.testing.assert_allclose(agg.aggregate(ups), np.mean(ups, axis=0), atol=1e-6)
        assert agg.verified == 1
        cts = [agg._f(f"u{i}.ct") for i in range(3)]
        saved = [open(c, "rb").read() for c in cts]
        # substitution: the server puts clinic 0's ciphertext in place of clinic 1's
        shutil.copy(cts[0], cts[1])
        with pytest.raises(RuntimeError, match="signature"):
            agg.verify_round(cts)
        for c, b in zip(cts, saved):
            open(c, "wb").write(b)
        # a wrong sum: the server returns one clinic's ciphertext as the sum
        shutil.copy(cts[2], agg._f("sum.ct"))
        with pytest.raises(RuntimeError, match="sum"):
            agg.verify_round(cts)
        # replay: the same signed updates offered in the next round
        agg.round += 1
        with pytest.raises(RuntimeError, match="signature"):
            agg.verify_round(cts)
    finally:
        agg.close()
