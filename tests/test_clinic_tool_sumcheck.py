"""Sum check in apps/clinic_tool.py (sum_check protocol): a clinic that sends the G of its images and an inflated C,
declared and signed honestly through the tool's own encrypt, passes the count check but not the sum check: every
honest clinic refuses to apply, is blocked and refuses later steps. An honest round passes both. The rounds hold
fewer images than the feature dimension, where trace(C^T G^+ C) equals the count exactly (with many more images than
dimensions the check has slack: see experiments/sum_check_size.py)."""
import os
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_clinic_tool_guard import _feat, ok, tool  # noqa: E402

from core import mhe  # noqa: E402

pytestmark = pytest.mark.skipif(not (mhe.available() and mhe.helper("pairmask")),
                                reason="mhe is not built (python scripts/build_mhe.py)")

# clinic_tool's own encrypt with client_stats replaced: G of the images, boost x C of labels shifted by one
BOOSTED = ("import sys; sys.path.insert(0, sys.argv[1]); import clinic_tool as CT; f = CT.client_stats; "
           "b = float(sys.argv[2]); CT.client_stats = lambda F, y, K: (f(F, y, K)[0], b * f(F, (y + 1) % K, K)[1]); "
           "sys.argv = ['clinic_tool.py'] + sys.argv[3:]; CT.main()")


D, K = 64, 3


def _consortium(tmp_path, n=3):
    cons = tmp_path / "cons"
    ok("init", "--dir", cons, "--classes", *[f"c{k}" for k in range(K)], "--dim", D, "--scheme", "threshold",
       "--parties", n)
    st = [tmp_path / f"s{c}" for c in range(n)]
    fps = [re.search(r"fingerprint ([0-9a-f]{16})", ok("keyshare", "--dir", cons, "--state", st[c], "--party", c))
           .group(1) for c in range(n)]
    for c in range(n):
        ok("pin", "--dir", cons, "--state", st[c], "--fingerprints", *fps)
    ok("combinekeys", "--dir", cons)
    return cons, st


def _data(seed, n):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(0).normal(size=(K, D))
    y = rng.integers(0, K, n)
    return (centers[y] + 0.7 * rng.normal(size=(n, D))).astype(np.float32), y


def boosted_encrypt(boost, *args):
    r = subprocess.run([sys.executable, "-c", BOOSTED, os.path.join(ROOT, "apps"), str(boost), "encrypt",
                        *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    assert r.returncode == 0, r.stdout + r.stderr


def test_boosted_c_blocks_and_honest_round_passes(tmp_path):
    cons, st = _consortium(tmp_path)
    fs = [_feat(tmp_path, f"f{c}", *_data(c + 1, 20)) for c in range(3)]
    ups = [tmp_path / f"u{c}.npz" for c in range(3)]
    for c in range(3):
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", fs[c], "--out", ups[c])
    shs = [tmp_path / f"sh{c}.npz" for c in range(3)]
    for c in range(3):
        ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", shs[c])
    for c in range(3):
        out = ok("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shs)
        assert "count check" in out and "sum check" in out
    # round 2: clinic 2 inflates its C two-fold
    gs = [_feat(tmp_path, f"g{c}", *_data(10 + c, 20)) for c in range(3)]
    ups = [tmp_path / f"v{c}.npz" for c in range(3)]
    for c in range(2):
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", gs[c], "--out", ups[c])
    boosted_encrypt(2.0, "--dir", cons, "--state", st[2], "--features", gs[2], "--out", ups[2])
    shs = [tmp_path / f"th{c}.npz" for c in range(3)]
    for c in range(3):
        ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", shs[c])
    for c in range(2):
        rc, out = tool("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shs)
        assert rc != 0 and "count check" in out and "an inflated C" in out and "blocked" in out, out
        assert (st[c] / "blocked.json").exists()
        rc, out = tool("encrypt", "--dir", cons, "--state", st[c], "--features", fs[c], "--out", tmp_path / "n.npz")
        assert rc != 0 and "this clinic is blocked" in out
