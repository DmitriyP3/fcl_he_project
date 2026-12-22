"""Browser clinic app (apps/web_clinic/app.html): one mixed round, clinic 0 in headless Edge, clinic 1 clinic_tool.py,
and the page's refusals. Opt-in (FCL_WEB_TEST=1): needs Microsoft Edge, scripts/build_web.py, build_web_app.py and
the MedMNIST+ 224 images."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

pytestmark = pytest.mark.skipif(os.environ.get("FCL_WEB_TEST") != "1", reason="opt-in: FCL_WEB_TEST=1")


@pytest.mark.parametrize("pq", [False, True])
def test_browser_clinic_app_round_and_refusals(pq, monkeypatch):
    import web_clinic as W
    if not (os.path.isfile(W.EDGE) and os.path.isfile(os.path.join(W.BUILD, "sig.wasm"))):
        pytest.skip("needs Edge, scripts/build_web.py and scripts/build_web_app.py")
    import keyauth_tool_check as KC
    from attack_repeats import current_keyauth
    current_keyauth(KC, W, monkeypatch.setattr)      # full-length fingerprints and share commitments
    # 3 clinics: with 2, each would learn the other's statistics, which init refuses without --min-others 0
    r = KC.run_browser("organamnist", 12345, 3, pq, 8795 + 2 * int(pq))
    assert r["browser_decrypt_rel_err"] < 1e-6 and r["browser_vs_native_rel"] < 1e-6
    for k in ("substituted_cpk_first", "substituted_cpk", "description", "outside_protocol"):
        assert r["W2"][k]["refused"] and not r["W2"][k]["published"], (k, r["W2"][k])
    assert len(r["W2"]["traversal_names_ignored"]) == 3
    if pq:
        assert r["W2_forged_ed25519"]["refused"]
    assert not any(r["leak_found"].values()) and r["control_found"] and not r["aggregator_served_code"]
