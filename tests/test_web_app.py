"""Browser clinic app (apps/web_clinic/app.html): one mixed round, clinic 0 in headless Edge, clinic 1 clinic_tool.py,
and the page's refusals. Opt-in (FCL_WEB_TEST=1): needs Microsoft Edge, scripts/build_web.py, build_web_app.py and
the MedMNIST+ 224 images."""
import os
import re
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

pytestmark = pytest.mark.skipif(os.environ.get("FCL_WEB_TEST") != "1", reason="opt-in: FCL_WEB_TEST=1")


def _current_protocol(monkeypatch, KC, W):
    """The harness (hashed in the protocols) predates full-length fingerprints and share commitments. This adds the
    missing protocol steps around it: full fingerprints for pin, and commit -> reveal -> apply --commits."""
    from share_commit_shim import with_commitments
    raw, full = KC.tool, {}

    def record(*args):
        rc, out = raw(None, "", *args)
        if args[0] == "keyshare" and rc == 0:
            fp = re.search(r"(?<!ML-DSA )fingerprint ([0-9a-f]{64})", out).group(1)
            full[int(args[args.index("--party") + 1])] = fp
        return rc, out
    run = with_commitments(record)
    monkeypatch.setattr(KC, "tool", lambda times, key, *args: run(*args))
    setup = KC.setup_native

    def setup_native(*a, **k):
        fps, mfps = setup(*a, **k)
        return {i: full[i] for i in fps}, mfps
    monkeypatch.setattr(KC, "setup_native", setup_native)

    class Hub(W.Hub):
        def __init__(self, *a):
            super().__init__(*a)
            put = self.jobs.put

            def put_job(job):
                if job["kind"] == "apply":
                    shares = [os.path.join(self.srv, s) for s in job["shares"]]
                    commits = [f"commit_{i}_r1.json" for i in range(len(shares))]
                    shutil.copy(os.path.join(self.srv, commits[0]), shares[0] + ".commit.json")
                    for i in range(1, len(shares)):
                        shutil.copy(shares[i] + ".commit.json", os.path.join(self.srv, commits[i]))
                    put({"id": "reveal", "kind": "reveal", "updates": job["updates"], "commits": commits})
                    r = self.done.get(timeout=600)
                    assert not r.get("error"), r["error"]
                    run.release(shares)
                    job = dict(job, commits=commits)
                put(job)
            self.jobs.put = put_job
    monkeypatch.setattr(W, "Hub", Hub)


@pytest.mark.parametrize("pq", [False, True])
def test_browser_clinic_app_round_and_refusals(pq, monkeypatch):
    import web_clinic as W
    if not (os.path.isfile(W.EDGE) and os.path.isfile(os.path.join(W.BUILD, "sig.wasm"))):
        pytest.skip("needs Edge, scripts/build_web.py and scripts/build_web_app.py")
    import keyauth_tool_check as KC
    _current_protocol(monkeypatch, KC, W)
    # 3 clinics: with 2, each would learn the other's statistics, which init refuses without --min-others 0
    r = KC.run_browser("organamnist", 12345, 3, pq, 8795 + 2 * int(pq))
    assert r["browser_decrypt_rel_err"] < 1e-6 and r["browser_vs_native_rel"] < 1e-6
    for k in ("substituted_cpk_first", "substituted_cpk", "description", "outside_protocol"):
        assert r["W2"][k]["refused"] and not r["W2"][k]["published"], (k, r["W2"][k])
    assert len(r["W2"]["traversal_names_ignored"]) == 3
    if pq:
        assert r["W2_forged_ed25519"]["refused"]
    assert not any(r["leak_found"].values()) and r["control_found"] and not r["aggregator_served_code"]
