"""Key authentication in apps/clinic_tool.py (masked_tool amendment 1): a server that substitutes the collective
public key, a clinic's key share or the consortium description is refused before anything is encrypted; with --pq
an Ed25519 forger is stopped by ML-DSA; in single-key mode a substituted public.ctx is never used by a clinic."""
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
from core.analytic import client_stats, feature_map  # noqa: E402

needs_mhe = pytest.mark.skipif(not mhe.available(), reason="mhe is not built (python scripts/build_mhe.py)")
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


def _consortium(tmp_path, n=3, pq=False):
    cons = tmp_path / "cons"
    ok("init", "--dir", cons, "--classes", *[f"c{k}" for k in range(K)], "--dim", D, "--scheme", "threshold",
       "--parties", n, *(["--pq"] if pq else []))
    st = [tmp_path / f"s{c}" for c in range(n)]
    fps, mfps = [], []
    for c in range(n):
        out = ok("keyshare", "--dir", cons, "--state", st[c], "--party", c)
        fps.append(re.search(r"fingerprint ([0-9a-f]{64})", out).group(1))
        if pq:
            mfps.append(re.search(r"ML-DSA fingerprint ([0-9a-f]{64})", out).group(1))
    for c in range(n):
        ok("pin", "--dir", cons, "--state", st[c], "--fingerprints", *fps,
           *(["--mldsa-fingerprints", *mfps] if pq else []))
    ok("combinekeys", "--dir", cons)
    if pq:
        for step in ("pqkey", "pqpair", "pqopen"):
            for c in range(n):
                ok(step, "--dir", cons, "--state", st[c])
    return cons, st


def _features(tmp_path, n, seed=0):
    rng = np.random.default_rng(seed)
    files, data = [], []
    for c in range(n):
        X, y = rng.normal(size=(30, D)), np.arange(30) % K
        f = tmp_path / f"f{c}.npz"
        np.savez(f, X=X, y=y)
        files.append(f)
        data.append((X, y))
    return files, data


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


def _round(tmp_path, cons, st, files, tag="u"):
    n = len(st)
    ups = [tmp_path / f"{tag}{c}.npz" for c in range(n)]
    for c in range(n):
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", files[c], "--out", ups[c])
    ok("aggregate", "--dir", cons, "--updates", *ups, "--out", tmp_path / f"{tag}sum.npz")
    shares = [tmp_path / f"{tag}sh{c}.npz" for c in range(n)]
    for c in range(n):
        ok("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--out", shares[c])
    for c in range(n):
        ok("apply", "--dir", cons, "--state", st[c], "--updates", *ups, "--shares", *shares)
    return ups


@needs_mhe
def test_substituted_key_share_and_description_are_refused(tmp_path):
    n = 3
    cons, st = _consortium(tmp_path, n)
    files, data = _features(tmp_path, n)
    good = (cons / "mhe_cpk.bin").read_bytes()
    # (a) the server's own public key in place of the collective one: no clinic encrypts
    evil = _evil_cpk(tmp_path, cons)
    (cons / "mhe_cpk.bin").write_bytes((evil / "mhe_cpk.bin").read_bytes())
    for c in range(n):
        rc, out = tool("encrypt", "--dir", cons, "--state", st[c], "--features", files[c], "--out", tmp_path / "x.npz")
        assert rc != 0 and "INVALID collective public key" in out and "not the combination" in out, out
    assert not (tmp_path / "x.npz").exists()
    (cons / "mhe_cpk.bin").write_bytes(good)
    # honest round: exact, every clinic the same statistics
    _round(tmp_path, cons, st, files)
    G = sum(client_stats(feature_map(X), y, K)[0] for X, y in data)
    for c in range(n):
        assert np.abs(np.load(st[c] / "model.npz")["G"] - G).max() < 1e-6
    # (b) a key share replaced as well and the collective key recombined from it: refused (verified before)
    (cons / "mhe_ckg_2.bin").write_bytes((evil / "mhe_ckg_0.bin").read_bytes())
    mhe.run("combinekeys", "-dir", cons)
    rc, out = tool("encrypt", "--dir", cons, "--state", st[0], "--features", files[0], "--out", tmp_path / "x.npz")
    assert rc != 0 and "changed after this clinic verified it" in out, out
    # ... and a clinic that has not verified it yet refuses the unsigned share
    os.remove(st[1] / "verified_keys.json")
    rc, out = tool("encrypt", "--dir", cons, "--state", st[1], "--features", files[1], "--out", tmp_path / "x.npz")
    assert rc != 0 and "INVALID mhe_ckg_2.bin" in out, out
    assert not (tmp_path / "x.npz").exists()


@needs_mhe
def test_changed_description_and_missing_record_are_refused(tmp_path):
    n = 3
    cons, st = _consortium(tmp_path, n)
    files, _ = _features(tmp_path, n)
    c = json.loads((cons / "consortium.json").read_text(encoding="utf-8"))
    c["pairmask"] = False                              # the server switches the pairwise masks off
    raw = (cons / "consortium.json").read_bytes()
    (cons / "consortium.json").write_text(json.dumps(c), encoding="utf-8")
    rc, out = tool("encrypt", "--dir", cons, "--state", st[0], "--features", files[0], "--out", tmp_path / "x.npz")
    assert rc != 0 and "INVALID consortium.json" in out, out
    (cons / "consortium.json").write_bytes(raw)
    os.remove(st[1] / "consortium_pin.json")           # a state without the record (an older version)
    rc, out = tool("encrypt", "--dir", cons, "--state", st[1], "--features", files[1], "--out", tmp_path / "x.npz")
    assert rc != 0 and "no key-authentication record" in out and "after-keyshare" in out, out
    rc, out = tool("decshare", "--dir", cons, "--state", st[1], "--updates", tmp_path / "x.npz", "--out",
                   tmp_path / "s.npz")
    assert rc != 0 and not (tmp_path / "s.npz").exists()
    assert not (tmp_path / "x.npz").exists()


@needs_mhe
def test_ml_dsa_stops_a_forged_ed25519_key_and_an_unsigned_update(tmp_path):
    if not (mhe.helper("pq") and mhe.helper("sig")):
        pytest.skip("mhe/pq or mhe/sig is not built")
    n = 3
    cons, st = _consortium(tmp_path, n, pq=True)
    files, data = _features(tmp_path, n, seed=1)
    ups = _round(tmp_path, cons, st, files)
    G = sum(client_stats(feature_map(X), y, K)[0] for X, y in data)
    assert np.abs(np.load(st[2] / "model.npz")["G"] - G).max() < 1e-6
    meta = hf.load_update(str(ups[0]))[1]
    assert len(bytes.fromhex(meta["mldsa"])) == 3309
    # an update of round 2 without its ML-DSA signature, or with clinic 0's in place of clinic 1's: refused
    up2 = [tmp_path / f"r2u{c}.npz" for c in range(n)]
    files2, _ = _features(tmp_path, n, seed=2)
    for c in range(n):
        ok("encrypt", "--dir", cons, "--state", st[c], "--features", files2[c], "--out", up2[c])
    bl, m1 = hf.load_update(str(up2[1]))
    m0 = hf.load_update(str(up2[0]))[1]
    for bad in (None, m0["mldsa"]):
        mm = dict(m1)
        if bad is None:
            del mm["mldsa"]
        else:
            mm["mldsa"] = bad
        hf.save_update(str(tmp_path / "bad.npz"), bl, mm)
        upd = [up2[0], tmp_path / "bad.npz", up2[2]]
        rc, out = tool("aggregate", "--dir", cons, "--updates", *upd, "--out", tmp_path / "s.npz")
        assert rc != 0 and "ML-DSA" in out, out
        rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", *upd, "--out", tmp_path / "s.npz")
        assert rc != 0 and "ML-DSA" in out, out
    assert not (tmp_path / "s.npz").exists()
    # a forged box key of clinic 1, signed with clinic 1's Ed25519 key (an Ed25519 forger): Ed25519 accepts it,
    # the hybrid check refuses it at a clinic that has not verified it before
    evil = _evil_cpk(tmp_path, cons)
    (cons / "mhe_box_1.pub").write_bytes((evil / "mhe_box_0.pub").read_bytes())
    mhe.run("sign", "-state", st[1], "-in", cons / "mhe_box_1.pub", "-context", "box|party=1",
            "-out", cons / "mhe_box_1.sig")
    assert "valid" in mhe.run("verify", "-dir", cons, "-state", st[0], "-party", 1, "-in", cons / "mhe_box_1.pub",
                              "-context", "box|party=1", "-sig", cons / "mhe_box_1.sig")
    os.remove(st[0] / "verified_keys.json")
    rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", *up2, "--out", tmp_path / "s.npz")
    assert rc != 0 and "INVALID mhe_box_1.pub" in out and "ML-DSA" in out, out


def test_single_key_mode_never_encrypts_under_public_ctx(tmp_path):
    """The server replaces public.ctx with a context of its own: clinics encrypt under their secret.ctx, so the
    server's secret does not decrypt their updates, and the clinics' sum still decrypts."""
    pytest.importorskip("tenseal")
    cons = tmp_path / "cons"
    ok("init", "--dir", cons, "--classes", *[f"c{k}" for k in range(K)], "--dim", D)
    ok("keygen", "--dir", cons)
    evil_sec, evil_pub = hf.make_contexts()
    (cons / "public.ctx").write_bytes(evil_pub)
    files, data = _features(tmp_path, 2)
    ups = [tmp_path / f"u{c}.npz" for c in range(2)]
    for c in range(2):
        ok("encrypt", "--dir", cons, "--state", tmp_path / f"s{c}", "--features", files[c], "--out", ups[c])
    blobs, meta = hf.load_update(str(ups[0]))
    v0 = hf.decrypt_vector(hf.load_context(evil_sec), blobs, meta["n_floats"])
    from core.analytic import pack
    true0 = pack(*client_stats(feature_map(data[0][0]), data[0][1], K))
    assert np.abs(v0 - true0).max() > 1.0                  # the server's key gives noise
    ok("aggregate", "--dir", cons, "--updates", *ups, "--out", tmp_path / "sum.npz")
    ok("apply", "--dir", cons, "--state", tmp_path / "s0", "--sum", tmp_path / "sum.npz")
    G = sum(client_stats(feature_map(X), y, K)[0] for X, y in data)
    assert np.abs(np.load(tmp_path / "s0" / "model.npz")["G"] - G).max() < 1e-4
    os.remove(cons / "secret.ctx")                         # a clinic without its own key does not encrypt
    rc, out = tool("encrypt", "--dir", cons, "--state", tmp_path / "s9", "--features", files[0], "--out",
                   tmp_path / "x.npz")
    assert rc != 0 and "secret.ctx" in out
