"""Demo backend (apps/demo/server.py): one encrypted task equals pooled training; the participant attack runs."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "apps", "demo"))

from core import mhe  # noqa: E402

pytestmark = pytest.mark.skipif(
    not mhe.available() or not os.path.exists(os.path.join(ROOT, "data", "features_primary_v2.npz")),
    reason="needs mhe.exe and data/features_primary_v2.npz")


def test_demo_task_matches_pooled_and_attack_runs():
    import server as S
    d = S.Demo()
    r = d.setup("blood", 150, 2)
    assert not r["secret_on_server"]
    x = d.run_task()
    h = x["history"][-1]
    assert x["rel_err"] < 1e-6
    assert abs(h["acc_fed"] - h["acc_pool"]) < 1e-9
    p = d.predict(0)
    assert abs(sum(p["fed"]) - 1) < 1e-9
    L = d.leakage()
    assert 0.0 <= L["auc"] <= 1.0 and L["reenc_changed"] > 0.9
    assert np.isfinite(L["pred_p2"])
    import shutil
    shutil.rmtree(d.dir, ignore_errors=True)


def test_audit_reads_result_files():
    import server as S
    for row in S.audit()["rows"]:
        assert row["before"] and row["after"] and row["cost"]
