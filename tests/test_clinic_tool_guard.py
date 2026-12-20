"""Checks against a participant in apps/clinic_tool.py (tool_guard protocol): declared, signed image counts; a thin
round (some clinic's statistics nearly alone in the sum) is postponed at encrypt (announce) or refused at decshare;
a count that the update does not hold is detected after decryption and blocks the clinic; a poisoned round is not
accepted with --holdout; an honest round with DP noise passes the count check."""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from share_commit_shim import with_commitments  # noqa: E402

sys.path.insert(0, ROOT)
from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402

pytestmark = pytest.mark.skipif(not (mhe.available() and mhe.helper("pairmask")),
                                reason="mhe is not built (python scripts/build_mhe.py)")
D, K = 16, 3


def tool(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", "clinic_tool.py"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


tool = with_commitments(tool)


def ok(*args):
    rc, out = tool(*args)
    assert rc == 0, out
    return out


def _consortium(tmp_path, n=3, *extra):
    cons = tmp_path / "cons"
    ok("init", "--dir", cons, "--classes", *[f"c{k}" for k in range(K)], "--dim", D, "--scheme", "threshold",
       "--parties", n, *extra)
    st = [tmp_path / f"s{c}" for c in range(n)]
    fps = [re.search(r"fingerprint ([0-9a-f]{64})", ok("keyshare", "--dir", cons, "--state", st[c], "--party", c))
           .group(1) for c in range(n)]
    for c in range(n):
        ok("pin", "--dir", cons, "--state", st[c], "--fingerprints", *fps)
    ok("combinekeys", "--dir", cons)
    return cons, st


def _data(seed, n, shift=0):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(0).normal(size=(K, D))
    y = rng.integers(0, K, n)
    X = (centers[y] + 0.7 * rng.normal(size=(n, D))).astype(np.float32)
    return X, (y + shift) % K


def _feat(tmp_path, name, X, y):
    f = tmp_path / f"{name}.npz"
    np.savez(f, X=X, y=y)
    return f


def _round(tmp_path, cons, st, feats, tag, announce=True, extra_apply=()):
    """encrypt (with announcements) / decshare / apply at every clinic; feats[c] is a file or None (empty)."""
    n = len(st)
    src = [("--features", f) if f is not None else ("--empty",) for f in feats]
    anns = []
    if announce:
        for c in range(n):
            anns.append(tmp_path / f"ann{tag}{c}.json")
            ok("announce", "--dir", cons, "--state", st[c], *src[c], "--out", anns[-1])
    ups = [tmp_path / f"u{tag}{c}.npz" for c in range(n)]
    for c in range(n):
        ok("encrypt", "--dir", cons, "--state", st[c], *src[c], "--out", ups[c],
           *(["--announcements", *anns] if announce else []))
    shs = [tmp_path / f"sh{tag}{c}.npz" for c in range(n)]
    for c in range(n):
        ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", shs[c])
    return ups, shs, [tool("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shs,
                           *extra_apply(c) if callable(extra_apply) else extra_apply) for c in range(n)]


def test_two_clinics_need_explicit_consent(tmp_path):
    rc, out = tool("init", "--dir", tmp_path / "c", "--classes", "a", "b", "--dim", D, "--scheme", "threshold",
                   "--parties", 2)
    assert rc != 0 and "--min-others 0" in out
    out = ok("init", "--dir", tmp_path / "c", "--classes", "a", "b", "--dim", D, "--scheme", "threshold",
             "--parties", 2, "--min-others", 0)
    assert "WARNING" in out
    assert json.loads((tmp_path / "c" / "consortium.json").read_text())["participant_checks"] is True


def test_thin_round_is_postponed_at_encrypt_and_refused_at_decshare(tmp_path):
    cons, st = _consortium(tmp_path)
    f0 = _feat(tmp_path, "f0", *_data(1, 30))
    # only clinic 0 has new images: the sum would be its statistics alone
    anns = []
    for c in range(3):
        anns.append(tmp_path / f"a{c}.json")
        ok("announce", "--dir", cons, "--state", st[c], *(("--features", f0) if c == 0 else ("--empty",)),
           "--out", anns[-1])
    before = {c: sorted(os.listdir(st[c])) for c in range(3)}
    for c in range(3):
        rc, out = tool("encrypt", "--dir", cons, "--state", st[c], *(("--features", f0) if c == 0 else ("--empty",)),
                       "--out", tmp_path / f"u{c}.npz", "--announcements", *anns)
        assert rc != 0 and "postponed" in out and "(nearly) alone" in out, out
        assert not (tmp_path / f"u{c}.npz").exists() and sorted(os.listdir(st[c])) == before[c]
    # an announcement whose count the server changed is refused at its signature
    rec = json.loads(anns[1].read_text())
    rec["n_images"] = 500
    anns[1].write_text(json.dumps(rec))
    rc, out = tool("encrypt", "--dir", cons, "--state", st[0], "--features", f0, "--out", tmp_path / "u0.npz",
                   "--announcements", *anns)
    assert rc != 0 and "invalid signature of clinic 1" in out
    # without announcements: encrypted, but no clinic issues a share for the thin sum
    ups = [tmp_path / f"v{c}.npz" for c in range(3)]
    for c in range(3):
        ok("encrypt", "--dir", cons, "--state", st[c], *(("--features", f0) if c == 0 else ("--empty",)),
           "--out", ups[c])
    for c in range(3):
        rc, out = tool("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", tmp_path / f"s{c}.npz")
        assert rc != 0 and "(nearly) alone" in out and not (tmp_path / f"s{c}.npz").exists()


def test_declared_count_is_signed_and_a_false_count_blocks(tmp_path):
    cons, st = _consortium(tmp_path)
    fs = [_feat(tmp_path, f"f{c}", *_data(c + 1, 30)) for c in range(2)]
    ups = [tmp_path / f"u{c}.npz" for c in range(3)]
    for c in range(2):
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", fs[c], "--out", ups[c])
    ok("encrypt", "--dir", cons, "--state", st[2], "--empty", "--out", ups[2])
    # (a) the server raises clinic 2's declared count: its signature no longer verifies
    blobs, meta = hf.load_update(str(ups[2]))
    hf.save_update(str(tmp_path / "t2.npz"), blobs, dict(meta, n_images=30))
    rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", ups[0], ups[1], tmp_path / "t2.npz",
                   "--out", tmp_path / "x.npz")
    assert rc != 0 and "INVALID signature of clinic 2" in out
    # (b) clinic 2 itself declares 30 images and sends none, signing the false count with its own key
    sig = tmp_path / "f.sig"
    (tmp_path / "f.ct").write_bytes(blobs[0])
    mhe.run("sign", "-state", st[2], "-in", tmp_path / "f.ct", "-context",
            f"update|party=2|round={meta['round']}|n=30", "-out", sig)
    hf.save_update(str(ups[2]), [blobs[0], sig.read_bytes()], dict(meta, n_images=30))
    shs = [tmp_path / f"sh{c}.npz" for c in range(3)]
    for c in range(3):                     # the declared counts pass the isolation rule: the shares are issued
        ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", shs[c])
    for c in range(2):                     # ... and the lie is found after decryption
        rc, out = tool("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shs)
        assert rc != 0 and "the clinics declared 90" in out and "blocked" in out, out
        assert not (st[c] / "model.npz").exists()
        for cmd in (("encrypt", "--features", fs[c], "--out", tmp_path / "n.npz"),
                    ("decshare", "--updates", *ups, "--out", tmp_path / "n.npz")):
            rc, out = tool(cmd[0], "--dir", cons, "--state", st[c], *cmd[1:])
            assert rc != 0 and "this clinic is blocked" in out


def test_holdout_rejects_a_poisoned_round_and_keeps_an_honest_one(tmp_path):
    cons, st = _consortium(tmp_path)
    hold = [_feat(tmp_path, f"h{c}", *_data(100 + c, 200)) for c in range(3)]
    fs = [_feat(tmp_path, f"f{c}", *_data(c + 1, 60)) for c in range(3)]
    _, _, res = _round(tmp_path, cons, st, fs, "a", extra_apply=lambda c: ("--holdout", hold[c]))
    for c in range(3):
        assert res[c][0] == 0 and "joint model kept" in res[c][1], res[c][1]
    # round 2: clinic 2 poisons with many images whose labels are shifted
    fs2 = [_feat(tmp_path, f"g{c}", *_data(10 + c, 60)) for c in range(2)]
    fs2.append(_feat(tmp_path, "g2", *_data(12, 1000, shift=1)))
    _, _, res = _round(tmp_path, cons, st, fs2, "b", extra_apply=lambda c: ("--holdout", hold[c]))
    for c in range(2):
        assert res[c][0] == 0 and "REJECTED" in res[c][1], res[c][1]
        m = np.load(st[c] / "model.npz")
        assert list(m["sources"]) == ["joint", "local"]
        # the model is round 1's joint statistics plus this clinic's own of round 2: 180 + 60 images
        assert abs(np.trace(m["G"]) - 240) < 1e-3
        acc = json.loads((st[c] / "acceptance_round_2.json").read_text())
        assert acc["holdout_acc_joint"] < acc["holdout_acc_local"] - 0.02


def test_dp_noise_passes_the_count_check(tmp_path):
    cons, st = _consortium(tmp_path)
    fs = [_feat(tmp_path, f"f{c}", *_data(c + 1, 40)) for c in range(3)]
    ups = [tmp_path / f"u{c}.npz" for c in range(3)]
    for c in range(3):
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", fs[c], "--out", ups[c], "--dp-eps", 1)
    shs = [tmp_path / f"sh{c}.npz" for c in range(3)]
    for c in range(3):
        ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", shs[c])
    for c in range(3):
        assert "count check" in ok("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shs)
