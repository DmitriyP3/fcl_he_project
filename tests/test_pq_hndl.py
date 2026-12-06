"""Harvest now, decrypt later: with classical X25519 sealing the recorded folder plus X25519 keys decrypts the sums
and, for t < N, every single update; with the hybrid ML-KEM layer (mhe/pq) the same attacker decrypts nothing."""
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from core import mhe  # noqa: E402


def _need():
    if not (mhe.available() and all(mhe.helper(h) for h in ("pq", "pairmask", "cancel"))):
        pytest.skip("mhe, pairmask, cancel and pq are not built (scripts/build_mhe.py, scripts/build_pq.py)")


@pytest.mark.parametrize("pq", [False, True])
def test_hndl_two_of_three(pq):
    _need()
    import pq_hndl as P
    rng = np.random.default_rng(5)
    vs = [rng.normal(size=600) for _ in range(3)]
    work = tempfile.mkdtemp(prefix="pqtest_")
    try:
        r = P.run_one(3, 2, pq, 0, work, vs=vs)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    assert r["honest_rel_err"] < 1e-6
    if not pq:
        assert r["sum_attack"]["decrypted"] and r["sum_attack"]["rel_err"] < 1e-6
        assert r["update_attack"]["key_rebuilt"] and max(r["update_attack"]["rel_err_per_clinic"]) < 1e-6
        assert r["colluders_attack"]["decrypted"]
    else:
        assert not r["sum_attack"]["decrypted"]
        assert not r["update_attack"]["key_rebuilt"]
        assert not r["colluders_attack"]["decrypted"] and r["colluders_attack"]["rel_err"] > 1e6
        c = r["control_full_break"]          # with ML-KEM broken too, the same steps succeed
        assert c["sum_attack"]["decrypted"] and max(c["update_attack"]["rel_err_per_clinic"]) < 1e-6


def test_hybrid_seal_needs_both_keys(tmp_path):
    """A copy sealed for clinic 1 opens only with clinic 1's X25519 AND ML-KEM keys."""
    _need()
    d, s = tmp_path / "d", [tmp_path / f"s{i}" for i in range(2)]
    mhe.run("setup", "-dir", d, "-parties", 2)
    for i in range(2):
        mhe.run("keyshare", "-dir", d, "-state", s[i], "-party", i)
    for i in range(2):
        mhe.run("signkey", "-dir", d, "-state", s[i], "-party", i)
    for i in range(2):
        mhe.run("pin", "-dir", d, "-state", s[i], "-trust-dir")
    for i in range(2):
        mhe.run_helper("pq", "keygen", "-dir", d, "-state", s[i])
    msg = tmp_path / "m.bin"
    msg.write_bytes(os.urandom(1000))
    mhe.run_helper("pq", "hseal", "-dir", d, "-state", s[0], "-to", 1, "-in", msg, "-out", tmp_path / "m.pq")
    mhe.run_helper("pq", "hopen", "-state", s[1], "-in", tmp_path / "m.pq", "-out", tmp_path / "o.bin")
    assert (tmp_path / "o.bin").read_bytes() == msg.read_bytes()
    for drop in ("mhe_box.key", "mhe_pq.key"):        # one leg replaced by another clinic's key
        bad = tmp_path / f"bad_{drop}"
        shutil.copytree(s[1], bad)
        shutil.copy(s[0] / drop, bad / drop)
        with pytest.raises(RuntimeError, match="cannot open"):
            mhe.run_helper("pq", "hopen", "-state", bad, "-in", tmp_path / "m.pq", "-out", tmp_path / "x.bin")
    with pytest.raises(RuntimeError, match="no copy"):
        mhe.run_helper("pq", "hopen", "-state", s[0], "-in", tmp_path / "m.pq", "-out", tmp_path / "x.bin")
