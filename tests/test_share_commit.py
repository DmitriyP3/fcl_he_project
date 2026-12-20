"""Share commitments in apps/clinic_tool.py (share_forgery_protocol): a clinic that releases its decryption share
last cannot replace the decrypted result (mhe/forge), no share is released before the whole set has committed, and
key fingerprints are full SHA-256."""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, pack  # noqa: E402

needs = pytest.mark.skipif(not (mhe.available() and mhe.helper("forge")),
                           reason="mhe or mhe_forge is not built (scripts/build_mhe.py, scripts/build_helpers.py)")
D, K, N = 16, 3, 3


def tool(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", "clinic_tool.py"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


def ok(*args):
    rc, out = tool(*args)
    assert rc == 0, out
    return out


def _data(seed, n=30):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D)) + np.repeat(np.eye(K, D) * 3, n // K + 1, axis=0)[:n]
    return X, np.arange(n) % K


def _round(tmp_path):
    cons, st = tmp_path / "cons", [tmp_path / f"s{c}" for c in range(N)]
    ok("init", "--dir", cons, "--classes", *"abc", "--dim", D, "--scheme", "threshold", "--parties", N)
    assert json.load(open(cons / "consortium.json"))["share_commit"] is True
    fps = []
    for c in range(N):
        fps.append(re.search(r"fingerprint ([0-9a-f]+)", ok("keyshare", "--dir", cons, "--state", st[c],
                                                            "--party", c)).group(1))
    assert {len(f) for f in fps} == {64}                      # full SHA-256
    rc, out = tool("pin", "--dir", cons, "--state", st[0], "--fingerprints", *[f[:16] for f in fps])
    assert rc != 0 and "INVALID verification key" in out      # a truncated fingerprint is not accepted
    for c in range(N):
        ok("pin", "--dir", cons, "--state", st[c], "--fingerprints", *fps)
    ok("combinekeys", "--dir", cons)
    ups = []
    for c in range(N):
        X, y = _data(c + 1)
        f = tmp_path / f"f{c}.npz"
        np.savez(f, X=X, y=y)
        ups.append(cons / f"u{c}.npz")
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", f, "--out", ups[-1])
    com = [cons / f"c{c}.json" for c in range(N)]
    for c in range(N):
        assert "commitment" in ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", com[c])
    return cons, st, ups, com


@needs
def test_reveal_waits_for_every_commitment_and_honest_round_decrypts(tmp_path):
    cons, st, ups, com = _round(tmp_path)
    rc, out = tool("reveal", "--dir", cons, "--state", st[0], "--updates", *ups, "--commits", *com[:2],
                   "--out", cons / "sh0.npz")
    assert rc != 0 and "must commit" in out
    bad = json.load(open(com[2]))
    bad["share_sha256"] = "0" * 64
    json.dump(bad, open(cons / "bad.json", "w"))
    rc, out = tool("reveal", "--dir", cons, "--state", st[0], "--updates", *ups, "--commits", *com[:2],
                   cons / "bad.json", "--out", cons / "sh0.npz")
    assert rc != 0 and "INVALID signature" in out
    shares = [cons / f"sh{c}.npz" for c in range(N)]
    for c in range(N):
        ok("reveal", "--dir", cons, "--state", st[c], "--updates", *ups, "--commits", *com, "--out", shares[c])
    rc, out = tool("apply", "--dir", cons, "--state", st[0], "--updates", *ups, "--shares", *shares)
    assert rc != 0 and "--commits" in out
    ok("apply", "--dir", cons, "--state", st[0], "--updates", *ups, "--shares", *shares, "--commits", *com)
    G = sum(client_stats(feature_map(_data(c + 1)[0]), _data(c + 1)[1], K)[0] for c in range(N))
    np.testing.assert_allclose(np.load(st[0] / "model.npz")["G"], G, atol=1e-6)


@needs
def test_a_share_forged_after_seeing_the_others_is_refused(tmp_path):
    cons, st, ups, com = _round(tmp_path)
    shares = [cons / f"sh{c}.npz" for c in range(N)]
    for c in range(N - 1):
        ok("reveal", "--dir", cons, "--state", st[c], "--updates", *ups, "--commits", *com, "--out", shares[c])
    # clinic 2 opens the others' shares, learns the sum and releases its committed share + Encode(T - sum)
    cts = []
    for i, u in enumerate(ups):
        cts.append(tmp_path / f"x{i}.ct")
        cts[-1].write_bytes(hf.load_update(str(u))[0][0])
    mhe.run("add", "-dir", cons, "-out", tmp_path / "sum.ct", *cts)
    others = []
    for c in range(N - 1):
        others.append(tmp_path / f"o{c}.bin")
        others[-1].write_bytes(hf.load_update(str(shares[c]))[0][0])
    X, y = _data(9, 90)
    pack(*client_stats(feature_map(X), (y + 1) % K, K)).astype("<f8").tofile(tmp_path / "T.f64")
    mhe.run_helper("forge", "-dir", cons, "-state", st[2], "-in", tmp_path / "sum.ct", "-own",
                   st[2] / "share_plain_round_1.bin", "-target", tmp_path / "T.f64", "-out", tmp_path / "f.bin",
                   "-seal-out", tmp_path / "f.sealed", *others)
    meta = hf.load_update(str(shares[0]))[1]
    hf.save_update(str(shares[2]), [(tmp_path / "f.sealed").read_bytes()], dict(meta, party=2))
    for c in range(N - 1):
        rc, out = tool("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shares,
                       "--commits", *com)
        assert rc != 0 and "clinic(s) [2]" in out, out
        assert not (st[c] / "model.npz").exists()
