"""Key authentication (apps/key_auth.py) and hybrid ML-DSA signatures (mhe/sig)."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import mhe  # noqa: E402

pytestmark = pytest.mark.skipif(not (mhe.available() and mhe.helper("sig")),
                                reason="mhe and mhe/sig are not built (scripts/build_mhe.py, build_helpers.py)")


def run(tool, *args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", tool), *map(str, args)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


def test_mldsa_signatures(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "mhe_params.json").write_text(json.dumps({"parties": 2}))
    fps = []
    for q in range(2):
        out = mhe.run_helper("sig", "keygen", "-dir", d, "-state", tmp_path / f"s{q}", "-party", q)
        fps.append(re.search(r"ML-DSA fingerprint ([0-9a-f]{16})", out).group(1))
    with pytest.raises(RuntimeError, match="INVALID ML-DSA verification key of clinic 1"):
        mhe.run_helper("sig", "pin", "-dir", d, "-state", tmp_path / "s0", "-fingerprints", f"{fps[0]},{fps[0]}")
    for q in range(2):
        mhe.run_helper("sig", "pin", "-dir", d, "-state", tmp_path / f"s{q}", "-fingerprints", ",".join(fps))
    msg, sg = tmp_path / "m.bin", tmp_path / "m.mldsa"
    msg.write_bytes(os.urandom(5000))
    mhe.run_helper("sig", "sign", "-state", tmp_path / "s1", "-in", msg, "-context", "update|party=1|round=1",
                   "-out", sg)
    assert len(sg.read_bytes()) == 3309                                       # ML-DSA-65
    ok = ("-dir", d, "-party", 1, "-in", msg, "-sig", sg)
    assert "valid" in mhe.run_helper("sig", "verify", "-state", tmp_path / "s0", "-context", "update|party=1|round=1",
                                     *ok)
    assert "valid" in mhe.run_helper("sig", "verify", "-context", "update|party=1|round=1", *ok)   # server
    with pytest.raises(RuntimeError, match="INVALID ML-DSA signature"):      # another round
        mhe.run_helper("sig", "verify", "-state", tmp_path / "s0", "-context", "update|party=1|round=2", *ok)
    with pytest.raises(RuntimeError, match="INVALID ML-DSA signature"):      # another clinic
        mhe.run_helper("sig", "verify", "-state", tmp_path / "s0", "-context", "update|party=1|round=1",
                       "-dir", d, "-party", 0, "-in", msg, "-sig", sg)
    msg.write_bytes(msg.read_bytes()[:-1] + b"\0")
    with pytest.raises(RuntimeError, match="INVALID ML-DSA signature"):      # altered file
        mhe.run_helper("sig", "verify", "-state", tmp_path / "s0", "-context", "update|party=1|round=1", *ok)
    # a key substituted in the folder after pinning is refused by a clinic
    shutil.copy(d / "mhe_mldsa_0.pub", d / "mhe_mldsa_1.pub")
    with pytest.raises(RuntimeError, match="differs from the pinned one"):
        mhe.run_helper("sig", "verify", "-state", tmp_path / "s0", "-context", "update|party=1|round=1", *ok)


def _evil_cpk(tmp_path, cons):
    """The public key of a one-party consortium with the same parameters, whose secret the server holds."""
    evil = tmp_path / "evil"
    evil.mkdir()
    pj = json.loads((cons / "mhe_params.json").read_text())
    pj["parties"], pj["threshold"] = 1, 1
    (evil / "mhe_params.json").write_text(json.dumps(pj))
    mhe.run("keyshare", "-dir", evil, "-state", tmp_path / "evs", "-party", 0)
    mhe.run("combinekeys", "-dir", evil)
    return evil


def test_substituted_collective_key_and_description_are_refused(tmp_path):
    cons, n = tmp_path / "cons", 3
    states = [tmp_path / f"s{i}" for i in range(n)]
    assert run("clinic_tool.py", "init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16,
               "--scheme", "threshold", "--parties", n)[0] == 0
    fps = []
    for i, st in enumerate(states):
        rc, out = run("clinic_tool.py", "keyshare", "--dir", cons, "--state", st, "--party", i)
        assert rc == 0, out
        fps.append(re.search(r"fingerprint ([0-9a-f]{16})", out).group(1))
        assert (st / "consortium_pin.json").exists()      # keyshare signs the share and records the description
    for st in states:
        assert run("clinic_tool.py", "pin", "--dir", cons, "--state", st, "--fingerprints", *fps)[0] == 0
    assert run("clinic_tool.py", "combinekeys", "--dir", cons)[0] == 0
    good = (cons / "mhe_cpk.bin").read_bytes()
    # (1) the server's own public key in place of the collective one: refused before anything is encrypted
    evil = _evil_cpk(tmp_path, cons)
    shutil.copy(evil / "mhe_cpk.bin", cons / "mhe_cpk.bin")
    rc, out = run("key_auth.py", "check", "--dir", cons, "--state", states[0])
    assert rc != 0 and "INVALID collective public key" in out and "not the combination" in out
    (cons / "mhe_cpk.bin").write_bytes(good)
    rc, out = run("key_auth.py", "check", "--dir", cons, "--state", states[0])
    assert rc == 0 and "verified" in out, out
    # (2) a key share replaced as well, so that the collective key is its combination: the share is unsigned
    (cons / "mhe_ckg_2.bin").write_bytes((evil / "mhe_ckg_0.bin").read_bytes())
    mhe.run("combinekeys", "-dir", cons)
    rc, out = run("key_auth.py", "check", "--dir", cons, "--state", states[1])
    assert rc != 0 and "INVALID mhe_ckg_2.bin" in out
    # ... and a clinic that verified the key before refuses the changed one
    rc, out = run("key_auth.py", "check", "--dir", cons, "--state", states[0])
    assert rc != 0 and "changed after this clinic verified it" in out
    # (3) the consortium description changed after keyshare (e.g. the masks switched off)
    c = json.loads((cons / "consortium.json").read_text(encoding="utf-8"))
    c["pairmask"] = False
    (cons / "consortium.json").write_text(json.dumps(c), encoding="utf-8")
    rc, out = run("key_auth.py", "check", "--dir", cons, "--state", states[2])
    assert rc != 0 and "INVALID consortium.json" in out
