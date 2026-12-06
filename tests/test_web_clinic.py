"""Browser clinic (apps/web_clinic): one mixed round, clinic 0 in headless Edge. Opt-in (FCL_WEB_TEST=1): needs
Microsoft Edge, scripts/build_web.py and the MedMNIST+ 224 images."""
import os
import shutil
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

pytestmark = pytest.mark.skipif(os.environ.get("FCL_WEB_TEST") != "1", reason="opt-in: FCL_WEB_TEST=1")


@pytest.mark.parametrize("pq", [False, True])
def test_browser_clinic_round(pq):
    import web_clinic as W
    if not (os.path.isfile(W.EDGE) and os.path.isdir(W.BUILD)):
        pytest.skip("needs Edge and scripts/build_web.py")
    work = tempfile.mkdtemp(prefix="webclinic_test_")
    try:
        data = os.path.join(work, "data")
        W.make_data("organamnist", 2, 12345, data)
        r = W.run_one("organamnist", 2, pq, 0, data, 8791, work)
        assert r["browser_decrypt_rel_err"] < 1e-6
        assert r["feature_cos_min"] > 0.9999
        assert r["lda_agree"] > 0.99
        assert not any(r["leak_found"].values()) and r["control_found"]
        assert not r["aggregator_served_code"]
    finally:
        shutil.rmtree(work, ignore_errors=True)
