"""End-to-end tests of apps/clinic_tool.py: separate processes exchanging files."""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("tenseal")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from share_commit_shim import with_commitments  # noqa: E402

from core.analytic import client_stats, feature_map, solve  # noqa: E402


def tool(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", "clinic_tool.py"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


tool = with_commitments(tool)


def _keyshares(cons, states):
    """keyshare at every clinic, then pin with the fingerprints each one printed (exchanged out of band)."""
    import re
    fps, mfps = [], []
    for c, st in enumerate(states):
        rc, out = tool("keyshare", "--dir", cons, "--state", st, "--party", c)
        assert rc == 0, out
        fps.append(re.search(r"fingerprint ([0-9a-f]{64})", out).group(1))
        m = re.search(r"ML-DSA fingerprint ([0-9a-f]+)", out)       # --pq: hybrid signatures
        if m:
            mfps.append(m.group(1))
    for st in states:
        rc, out = tool("pin", "--dir", cons, "--state", st, "--fingerprints", *fps,
                       *(["--mldsa-fingerprints", *mfps] if mfps else []))
        assert rc == 0, out
    return fps


def _box_refused(out, c):
    """Refused by the key check of apps/key_auth.py (since masked_tool amendment 1) or, as before, by mhe."""
    return f"INVALID box key of clinic {c}" in out or f"INVALID mhe_box_{c}.pub" in out


def _data(seed, n, d=16, K=3):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(0).normal(size=(K, d))
    y = rng.integers(0, K, n)
    return (centers[y] + 0.5 * rng.normal(size=(n, d))).astype(np.float32), y


def test_three_clinics_two_rounds_equal_centralized(tmp_path):
    cons = tmp_path / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16)[0] == 0
    assert tool("keygen", "--dir", cons)[0] == 0
    allX, ally = [], []
    for rnd in range(2):                                   # two consecutive tasks
        ups = []
        for c in range(3):
            X, y = _data(10 * rnd + c + 1, 40)
            allX.append(X)
            ally.append(y)
            f = tmp_path / f"f{rnd}{c}.npz"
            np.savez(f, X=X, y=y, classes=np.array(["a", "b", "c"]))
            u = tmp_path / f"u{rnd}{c}.npz"
            assert tool("encrypt", "--dir", cons, "--state", tmp_path / f"s{c}",
                        "--features", f, "--out", u)[0] == 0
            ups.append(u)
        s = tmp_path / f"sum{rnd}.npz"
        rc, out = tool("aggregate", "--dir", cons, "--updates", *ups, "--out", s)
        assert rc == 0 and "no secret key" in out
        for c in range(3):
            assert tool("apply", "--dir", cons, "--state", tmp_path / f"s{c}", "--sum", s)[0] == 0
    # every clinic ends up with the model trained on the pooled data
    X, y = np.vstack(allX), np.concatenate(ally)
    G, C = client_stats(feature_map(X), y, 3)
    W = solve(G, C, 1e-2)
    for c in range(3):
        m = np.load(tmp_path / f"s{c}" / "model.npz")
        np.testing.assert_allclose(solve(m["G"], m["C"], 1e-2), W, atol=1e-4)
    Xt, yt = _data(99, 200)
    ft = tmp_path / "test.npz"
    np.savez(ft, X=Xt, y=yt)
    rc, out = tool("evaluate", "--dir", cons, "--state", tmp_path / "s0", "--features", ft)
    assert rc == 0
    acc = float(out.split("accuracy:")[1].split()[0])
    assert acc == pytest.approx(float((np.argmax(feature_map(Xt) @ W, 1) == yt).mean()), abs=1e-9)


def test_resubmission_and_double_apply_are_blocked(tmp_path):
    cons = tmp_path / "cons"
    tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16)
    tool("keygen", "--dir", cons)
    X, y = _data(1, 30)
    f = tmp_path / "f.npz"
    np.savez(f, X=X, y=y)
    st = tmp_path / "s"
    assert tool("encrypt", "--dir", cons, "--state", st, "--features", f, "--out", tmp_path / "u1.npz")[0] == 0
    rc, out = tool("encrypt", "--dir", cons, "--state", st, "--features", f, "--out", tmp_path / "u2.npz")
    assert rc == 0 and "0 images" in out                   # resubmitted images are not counted
    tool("aggregate", "--dir", cons, "--updates", tmp_path / "u1.npz", tmp_path / "u2.npz",
         "--out", tmp_path / "sum.npz")
    assert tool("apply", "--dir", cons, "--state", st, "--sum", tmp_path / "sum.npz")[0] == 0
    rc, out = tool("apply", "--dir", cons, "--state", st, "--sum", tmp_path / "sum.npz")
    assert rc != 0 and "already applied" in out
    m = np.load(st / "model.npz")
    assert abs(np.trace(m["G"]) - 30) < 1e-3               # 30 images, not 60


def test_server_context_cannot_decrypt(tmp_path):
    from core import he_files as hf
    sec, pub = hf.make_contexts()
    pctx, sctx = hf.load_context(pub), hf.load_context(sec)
    assert not hf.has_secret_key(pctx) and hf.has_secret_key(sctx)
    blobs = hf.encrypt_vector(pctx, np.arange(5000, dtype=float))
    total = hf.add_ciphertexts(pctx, [blobs, blobs])
    np.testing.assert_allclose(hf.decrypt_vector(sctx, total, 5000),
                               2 * np.arange(5000), atol=1e-4)
    import tenseal as ts
    with pytest.raises(ValueError):
        ts.ckks_vector_from(pctx, total[0]).decrypt()


def test_bad_labels_rejected(tmp_path):
    cons = tmp_path / "cons"
    tool("init", "--dir", cons, "--classes", "a", "b", "--dim", 16)
    tool("keygen", "--dir", cons)
    X, _ = _data(1, 10)
    f = tmp_path / "f.npz"
    np.savez(f, X=X, y=np.full(10, 5))
    rc, out = tool("encrypt", "--dir", cons, "--state", tmp_path / "s", "--features", f,
                   "--out", tmp_path / "u.npz")
    assert rc != 0 and "outside the consortium classes" in out


def test_threshold_mode_no_party_holds_the_key(tmp_path):
    """Threshold mode: pooled-data model, and no clinic can decrypt another one's update."""
    from core import mhe
    if not mhe.available():
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = tmp_path / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16,
                "--scheme", "threshold", "--parties", 3)[0] == 0
    rc, out = tool("keygen", "--dir", cons)
    assert rc != 0                                           # no shared key in this mode
    _keyshares(cons, [tmp_path / f"s{c}" for c in range(3)])
    assert tool("combinekeys", "--dir", cons)[0] == 0
    allX, ally, ups = [], [], []
    for c in range(3):
        X, y = _data(c + 1, 40)
        allX.append(X)
        ally.append(y)
        f = tmp_path / f"f{c}.npz"
        np.savez(f, X=X, y=y)
        u = tmp_path / f"u{c}.npz"
        assert tool("encrypt", "--dir", cons, "--state", tmp_path / f"s{c}", "--features", f, "--out", u)[0] == 0
        ups.append(u)
    shares = []
    for c in range(3):
        sh = tmp_path / f"sh{c}.npz"
        assert tool("decshare", "--dir", cons, "--state", tmp_path / f"s{c}", "--updates", *ups,
                    "--out", sh)[0] == 0
        shares.append(sh)
    tool.release(shares)
    # the shares are sealed for the clinics: the server, which relays them and can add the updates itself,
    # cannot combine them without a clinic's private state
    from core import he_files as hf
    from core import mhe
    cts = []
    for i, u in enumerate(ups):
        cts.append(tmp_path / f"srv{i}.ct")
        cts[-1].write_bytes(hf.load_update(u)[0][0])
    mhe.run("add", "-dir", cons, "-out", tmp_path / "srv_sum.ct", *cts)
    raw = []
    for i, sh in enumerate(shares):
        raw.append(tmp_path / f"srv_sh{i}.bin")
        raw[-1].write_bytes(hf.load_update(sh)[0][0])
    with pytest.raises(RuntimeError, match="sealed"):
        mhe.run("combinedec", "-dir", cons, "-in", tmp_path / "srv_sum.ct", "-out", tmp_path / "srv.f64", *raw)
    # no share is issued for an incomplete set, i.e. for another clinic's single update
    rc, out = tool("decshare", "--dir", cons, "--state", tmp_path / "s0", "--updates", ups[1],
                   "--out", tmp_path / "x.npz")
    assert rc != 0 and "ALL" in out
    # two shares out of three are not enough
    rc, out = tool("apply", "--dir", cons, "--state", tmp_path / "s0", "--updates", *ups,
                   "--shares", *shares[:2])
    assert rc != 0
    assert tool("apply", "--dir", cons, "--state", tmp_path / "s0", "--updates", *ups,
                "--shares", *shares)[0] == 0
    rc, out = tool("apply", "--dir", cons, "--state", tmp_path / "s0", "--updates", *ups,
                   "--shares", *shares)
    assert rc != 0 and "already applied" in out
    X, y = np.vstack(allX), np.concatenate(ally)
    G, C = client_stats(feature_map(X), y, 3)
    m = np.load(tmp_path / "s0" / "model.npz")
    np.testing.assert_allclose(solve(m["G"], m["C"], 1e-2), solve(G, C, 1e-2), atol=1e-5)


def _threshold_consortium(tmp_path, n=3):
    cons = tmp_path / "cons"
    tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16,
         "--scheme", "threshold", "--parties", n)
    _keyshares(cons, [tmp_path / f"s{c}" for c in range(n)])
    tool("combinekeys", "--dir", cons)
    return cons


def _submit(tmp_path, cons, c, seed, tag):
    X, y = _data(seed, 30)
    f = tmp_path / f"f{tag}{c}.npz"
    np.savez(f, X=X, y=y)
    u = tmp_path / f"u{tag}{c}.npz"
    assert tool("encrypt", "--dir", cons, "--state", tmp_path / f"s{c}", "--features", f, "--out", u)[0] == 0
    return u


def test_active_server_cannot_substitute_or_replay_updates(tmp_path):
    """A server substituting, duplicating or replaying ciphertexts is detected."""
    from core import he_files as hf
    from core import mhe
    if not mhe.available():
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = _threshold_consortium(tmp_path)
    ups = [_submit(tmp_path, cons, c, c + 1, "a") for c in range(3)]
    st0 = tmp_path / "s0"

    # 1) substitution: the server encrypts zeros under the public key and passes them off as clinic 1
    blobs, meta = hf.load_update(ups[1])
    mhe.write_vec(str(tmp_path / "z.f64"), np.zeros(meta["n_floats"]))
    mhe.run("encrypt", "-dir", cons, "-in", tmp_path / "z.f64", "-out", tmp_path / "z.ct")
    fake = tmp_path / "fake.npz"
    hf.save_update(str(fake), [open(tmp_path / "z.ct", "rb").read(), blobs[1]], meta)
    rc, out = tool("decshare", "--dir", cons, "--state", st0, "--updates", ups[0], fake, ups[2],
                   "--out", tmp_path / "x.npz")
    assert rc != 0 and "INVALID" in out

    # 2) duplication: clinic 2's update is used twice instead of clinic 1's
    rc, out = tool("decshare", "--dir", cons, "--state", st0, "--updates", ups[0], ups[2], ups[2],
                   "--out", tmp_path / "x.npz")
    assert rc != 0

    # 3) an honest round succeeds
    shares = []
    for c in range(3):
        sh = tmp_path / f"sh{c}.npz"
        assert tool("decshare", "--dir", cons, "--state", tmp_path / f"s{c}", "--updates", *ups,
                    "--out", sh)[0] == 0
        shares.append(sh)
    for c in range(3):
        assert tool("apply", "--dir", cons, "--state", tmp_path / f"s{c}", "--updates", *ups,
                    "--shares", *shares)[0] == 0

    # 4) replay: in the next round the server reuses old ciphertexts of clinics 1 and 2
    new0 = _submit(tmp_path, cons, 0, 11, "b")
    rc, out = tool("decshare", "--dir", cons, "--state", st0, "--updates", new0, ups[1], ups[2],
                   "--out", tmp_path / "x.npz")
    assert rc != 0 and "round" in out

    # 5) within a round a clinic issues a share for one sum only
    new = [new0] + [_submit(tmp_path, cons, c, 11 + c, "b") for c in (1, 2)]
    assert tool("decshare", "--dir", cons, "--state", st0, "--updates", *new,
                "--out", tmp_path / "ok.npz")[0] == 0
    (tmp_path / "s2" / "mask_peers_round_2.txt").unlink()  # colluding clinic 2 bypasses its own tool
    alt2 = _submit(tmp_path, cons, 2, 99, "c")           # and sends another update
    rc, out = tool("decshare", "--dir", cons, "--state", st0, "--updates", new[0], new[1], alt2,
                   "--out", tmp_path / "x.npz")
    assert rc != 0 and "DIFFERENT sum" in out


def test_fault_tolerance_three_of_five(tmp_path):
    """3-of-5 scheme: the round completes with two clinics offline."""
    from core import mhe
    if not mhe.available():
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = tmp_path / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 5, "--threshold-t", 3)[0] == 0
    st = [tmp_path / f"s{c}" for c in range(5)]
    _keyshares(cons, st)
    assert tool("combinekeys", "--dir", cons)[0] == 0
    for c in range(5):
        assert tool("tshare", "--dir", cons, "--state", st[c])[0] == 0
    for c in range(5):
        assert tool("tcombine", "--dir", cons, "--state", st[c])[0] == 0
    online = [0, 2, 3]                                      # clinics 1 and 4 are offline
    ups, allX, ally = [], [], []
    for c in online:
        X, y = _data(c + 1, 40)
        allX.append(X)
        ally.append(y)
        f = tmp_path / f"f{c}.npz"
        np.savez(f, X=X, y=y)
        u = tmp_path / f"u{c}.npz"
        assert tool("encrypt", "--dir", cons, "--state", st[c], "--features", f, "--out", u,
                    "--peers", *online)[0] == 0
        ups.append(u)
    # two updates are not enough: a sum of two would reveal each one to the other
    rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", ups[0], ups[1],
                   "--active", 0, 2, 3, "--out", tmp_path / "x.npz")
    assert rc != 0 and "at least" in out
    shares = []
    for c in online:
        sh = tmp_path / f"sh{c}.npz"
        rc, out = tool("decshare", "--dir", cons, "--state", st[c], "--updates", *ups,
                       "--active", *online, "--out", sh)
        assert rc == 0, out
        shares.append(sh)
    # a clinic outside the active set cannot issue a share
    rc, out = tool("decshare", "--dir", cons, "--state", st[1], "--updates", *ups,
                   "--active", *online, "--out", tmp_path / "x.npz")
    assert rc != 0
    # two shares out of three are not enough
    assert tool("apply", "--dir", cons, "--state", st[0], "--updates", *ups, "--shares", *shares[:2])[0] != 0
    assert tool("apply", "--dir", cons, "--state", st[0], "--updates", *ups, "--shares", *shares)[0] == 0
    # a clinic that was offline catches up later from the same files
    assert tool("apply", "--dir", cons, "--state", st[4], "--updates", *ups, "--shares", *shares)[0] == 0
    X, y = np.vstack(allX), np.concatenate(ally)
    G, C = client_stats(feature_map(X), y, 3)
    for c in (0, 4):
        m = np.load(st[c] / "model.npz")
        np.testing.assert_allclose(solve(m["G"], m["C"], 1e-2), solve(G, C, 1e-2), atol=1e-5)


def test_server_cannot_substitute_a_box_key(tmp_path):
    """Box keys are signed by their clinic: a server that puts its own X25519 key in place of a clinic's
    gets nothing sealed for it (neither decryption shares nor Shamir shares)."""
    from core import mhe
    if not mhe.available():
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = tmp_path / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 3, "--threshold-t", 2)[0] == 0
    st = [tmp_path / f"s{c}" for c in range(3)]
    _keyshares(cons, st)
    assert tool("combinekeys", "--dir", cons)[0] == 0
    for c in range(3):
        assert (cons / f"mhe_box_{c}.sig").exists()
    genuine = (cons / "mhe_box_1.pub").read_bytes()
    fake = os.urandom(32)                                  # any 32 bytes are an X25519 public key
    (cons / "mhe_box_1.pub").write_bytes(fake)
    rc, out = tool("tshare", "--dir", cons, "--state", st[0])
    assert rc != 0 and _box_refused(out, 1)
    assert not (cons / "mhe_tshare_0_to_1.bin").exists()
    (cons / "mhe_box_1.pub").write_bytes(genuine)
    for c in range(3):
        assert tool("tshare", "--dir", cons, "--state", st[c])[0] == 0
    for c in range(3):
        assert tool("tcombine", "--dir", cons, "--state", st[c])[0] == 0
    ups = []
    for c in range(3):
        X, y = _data(c + 1, 40)
        f = tmp_path / f"f{c}.npz"
        np.savez(f, X=X, y=y)
        u = tmp_path / f"u{c}.npz"
        assert tool("encrypt", "--dir", cons, "--state", st[c], "--features", f, "--out", u)[0] == 0
        ups.append(u)
    sh = tmp_path / "sh0.npz"
    (cons / "mhe_box_2.pub").write_bytes(fake)            # substituted after the setup as well
    rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", *ups, "--active", 0, 2,
                   "--out", sh)
    assert rc != 0 and _box_refused(out, 2) and not sh.exists()
    # a genuine key and signature of another clinic do not pass for clinic 2 either (the party is signed)
    (cons / "mhe_box_2.pub").write_bytes((cons / "mhe_box_0.pub").read_bytes())
    (cons / "mhe_box_2.sig").write_bytes((cons / "mhe_box_0.sig").read_bytes())
    rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", *ups, "--active", 0, 2,
                   "--out", sh)
    assert rc != 0 and _box_refused(out, 2)
    (cons / "mhe_box_2.sig").unlink()                     # a missing signature is refused too
    rc, out = tool("decshare", "--dir", cons, "--state", st[0], "--updates", *ups, "--active", 0, 2,
                   "--out", sh)
    assert rc != 0 and _box_refused(out, 2)


def test_server_cannot_substitute_all_keys_of_a_clinic(tmp_path):
    """The attack of the tenth review: the server replaces a clinic's box key, the box-key signature AND its
    verification key with keys of its own. Pinned verification keys (fingerprints exchanged out of band) catch it;
    pinning with wrong fingerprints is refused."""
    from core import mhe
    if not mhe.available():
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = tmp_path / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 3, "--threshold-t", 2)[0] == 0
    st = [tmp_path / f"s{c}" for c in range(3)]
    fps = _keyshares(cons, st)
    assert tool("combinekeys", "--dir", cons)[0] == 0
    # the server, which writes the shared folder, makes its own signing and box keys for clinic 1
    srv_dir, srv_state = tmp_path / "srv", tmp_path / "srv_state"
    srv_dir.mkdir()
    for f in ("mhe_params.json",):
        (srv_dir / f).write_bytes((cons / f).read_bytes())
    mhe.run("keyshare", "-dir", srv_dir, "-state", srv_state, "-party", 1)
    mhe.run("signkey", "-dir", srv_dir, "-state", srv_state, "-party", 1)
    for f in ("mhe_box_1.pub", "mhe_box_1.sig", "mhe_sig_1.pub"):
        (cons / f).write_bytes((srv_dir / f).read_bytes())
    rc, out = tool("tshare", "--dir", cons, "--state", st[0])
    assert rc != 0 and "INVALID verification key of clinic 1" in out
    assert not (cons / "mhe_tshare_0_to_1.bin").exists()
    # a clinic that pins now, with the genuine fingerprints, refuses the substituted folder
    st3 = tmp_path / "late"
    st3.mkdir()
    for f in ("mhe_sig.key",):
        (st3 / f).write_bytes((st[2] / f).read_bytes())
    rc, out = tool("pin", "--dir", cons, "--state", st3, "--fingerprints", *fps)
    assert rc != 0 and "INVALID verification key of clinic 1" in out
    # pin without fingerprints is refused outside a simulation
    rc, out = tool("pin", "--dir", cons, "--state", st3)
    assert rc != 0 and "fingerprints" in out



def _cancel_attack(tmp_path, cons, tag):
    """Clinics 0 (victim) and 1 are honest; clinic 2 submits Enc(own) - ct_1, signed with its own key."""
    from core import he_files as hf
    from core import mhe
    ups = [_submit(tmp_path, cons, c, c + 1, tag) for c in range(3)]
    blobs1, _ = hf.load_update(ups[1])
    blobs2, meta2 = hf.load_update(ups[2])
    for name, b in (("own.ct", blobs2[0]), ("c1.ct", blobs1[0])):
        (tmp_path / f"{tag}{name}").write_bytes(b)
    forged = tmp_path / f"{tag}forged.ct"
    mhe.run_helper("cancel", "-dir", cons, "-own", tmp_path / f"{tag}own.ct", "-out", forged, tmp_path / f"{tag}c1.ct")
    mhe.run("sign", "-state", tmp_path / "s2", "-in", forged,
            "-context", f"update|party={meta2['party']}|round={meta2['round']}|n={meta2['n_images']}",
            "-out", tmp_path / f"{tag}forged.sig")
    hf.save_update(str(ups[2]), [forged.read_bytes(), (tmp_path / f"{tag}forged.sig").read_bytes()], meta2)
    # the deviating clinic records the forged update as its own
    digest = hashlib.sha256(forged.read_bytes()).hexdigest()
    (tmp_path / "s2" / "last_update.txt").write_text(f"{meta2['round']} {digest}")
    shares = []
    for c in range(3):                         # every check before decryption passes
        sh = tmp_path / f"{tag}sh{c}.npz"
        rc, out = tool("decshare", "--dir", cons, "--state", tmp_path / f"s{c}", "--updates", *ups, "--out", sh)
        assert rc == 0, out
        shares.append(sh)
    tool.release(shares)
    return ups, shares


def test_ciphertext_cancellation_is_defeated_by_pairwise_masks(tmp_path):
    """Without masks a deviating clinic that submits own - ct_1 obtains clinic 0's exact statistics from the honest
    decryption; with pairwise masks (the default) the sum decrypts to noise, which apply refuses."""
    from core import mhe
    if not (mhe.available() and mhe.helper("cancel") and mhe.helper("pairmask")):
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    G0, C0 = client_stats(feature_map(_data(1, 30)[0]), _data(1, 30)[1], 3)
    G2, C2 = client_stats(feature_map(_data(3, 30)[0]), _data(3, 30)[1], 3)
    # 1) the attack on a consortium without masks
    plain = tmp_path / "plain"
    plain.mkdir()
    cons = plain / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 3, "--no-pairmask")[0] == 0
    _keyshares(cons, [plain / f"s{c}" for c in range(3)])
    assert tool("combinekeys", "--dir", cons)[0] == 0
    ups, shares = _cancel_attack(plain, cons, "a")
    # the deviating clinic decrypts the sum itself (its own apply would refuse it: the count check below)
    from core import he_files as hf
    from core.analytic import unpack
    cts, shs = [], []
    for i, u in enumerate(ups):
        cts.append(plain / f"x{i}.ct")
        cts[-1].write_bytes(hf.load_update(str(u))[0][0])
    for i, f in enumerate(shares):
        shs.append(plain / f"xs{i}.bin")
        shs[-1].write_bytes(hf.load_update(str(f))[0][0])
    mhe.run("add", "-dir", cons, "-out", plain / "xsum.ct", *cts)
    mhe.run("combinedec", "-dir", cons, "-state", plain / "s2", "-in", plain / "xsum.ct", "-out", plain / "xv.f64",
            *shs)
    G, C = unpack(mhe.read_vec(plain / "xv.f64"), 16, 3)
    np.testing.assert_allclose(G - G2, G0, atol=1e-6)       # the victim's statistics, exactly
    np.testing.assert_allclose(C - C2, C0, atol=1e-6)
    # the honest clinics detect it afterwards: the sum holds 60 images, 90 were declared; they block themselves
    for c in (0, 1):
        rc, out = tool("apply", "--dir", cons, "--state", plain / f"s{c}", "--updates", *ups, "--shares", *shares)
        assert rc != 0 and "the clinics declared 90" in out and (plain / f"s{c}" / "blocked.json").exists(), out
    # 2) the same attack with pairwise masks
    cons = _threshold_consortium(tmp_path)
    ups, shares = _cancel_attack(tmp_path, cons, "b")
    for c in range(3):
        rc, out = tool("apply", "--dir", cons, "--state", tmp_path / f"s{c}", "--updates", *ups, "--shares", *shares)
        assert rc != 0 and "does not decrypt to statistics" in out
        assert not (tmp_path / f"s{c}" / "model.npz").exists()


def test_pairwise_masks_hide_a_single_update_from_a_decrypting_coalition(tmp_path):
    """Even if a coalition holding enough key shares decrypts one clinic's ciphertext alone, it gets noise."""
    from core import he_files as hf
    from core import mhe
    if not (mhe.available() and mhe.helper("pairmask")):
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = _threshold_consortium(tmp_path)
    ups = [_submit(tmp_path, cons, c, c + 1, "a") for c in range(3)]
    blobs, meta = hf.load_update(ups[0])
    ct = tmp_path / "x.ct"
    ct.write_bytes(blobs[0])
    files = []
    for c in range(3):
        files.append(tmp_path / f"x{c}.sh")
        mhe.run("decshare", "-dir", cons, "-state", tmp_path / f"s{c}", "-in", ct, "-out", files[-1])
    mhe.run("combinedec", "-dir", cons, "-in", ct, "-out", tmp_path / "x.f64", *files)
    v = mhe.read_vec(str(tmp_path / "x.f64"))[:meta["n_floats"]]
    assert np.abs(v).max() > 1e12
    # the honest round still decrypts exactly
    shares = []
    for c in range(3):
        sh = tmp_path / f"sh{c}.npz"
        assert tool("decshare", "--dir", cons, "--state", tmp_path / f"s{c}", "--updates", *ups, "--out", sh)[0] == 0
        shares.append(sh)
    assert tool("apply", "--dir", cons, "--state", tmp_path / "s0", "--updates", *ups, "--shares", *shares)[0] == 0
    X = np.vstack([_data(c + 1, 30)[0] for c in range(3)])
    y = np.concatenate([_data(c + 1, 30)[1] for c in range(3)])
    G, C = client_stats(feature_map(X), y, 3)
    m = np.load(tmp_path / "s0" / "model.npz")
    np.testing.assert_allclose(m["G"], G, atol=1e-6)


def test_a_clinic_does_not_mask_two_updates_for_the_same_round(tmp_path):
    from core import mhe
    if not (mhe.available() and mhe.helper("pairmask")):
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = _threshold_consortium(tmp_path)
    _submit(tmp_path, cons, 0, 1, "a")
    X, y = _data(5, 30)
    f = tmp_path / "again.npz"
    np.savez(f, X=X, y=y)
    rc, out = tool("encrypt", "--dir", cons, "--state", tmp_path / "s0", "--features", f, "--out", tmp_path / "x.npz")
    assert rc != 0 and "already sent a masked update" in out


def _three_of_five(tmp_path, min_others=1):
    cons = tmp_path / "cons"
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 5, "--threshold-t", 3, "--min-others", min_others)[0] == 0
    st = [tmp_path / f"s{c}" for c in range(5)]
    _keyshares(cons, st)
    assert tool("combinekeys", "--dir", cons)[0] == 0
    for c in range(5):
        assert tool("tshare", "--dir", cons, "--state", st[c])[0] == 0
    for c in range(5):
        assert tool("tcombine", "--dir", cons, "--state", st[c])[0] == 0
    return cons, st


def test_review_fixes_peer_sets_and_spent_images(tmp_path):
    """t < N: a note without --peers; a set of clinics is never reused (A -> B -> A); the images of a masked update
    are spent even if the round is repeated with other clinics (sending them again would let a clinic that decrypts
    both sums take their difference: the dropped clinic's update); --peers without masks is refused."""
    from core import mhe
    if not (mhe.available() and mhe.helper("pairmask")):
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    # --min-others 0: the round below has two clinics with images (clinic 0's update is empty, its images spent),
    # which the default isolation rule refuses (tests/test_clinic_tool_guard.py)
    cons, st = _three_of_five(tmp_path, min_others=0)
    X, y = _data(1, 40)
    f = tmp_path / "f0.npz"
    np.savez(f, X=X, y=y)
    enc = ("encrypt", "--dir", cons, "--state", st[0], "--features", f, "--out")
    rc, out = tool(*enc, tmp_path / "n.npz")
    assert rc == 0 and "note:" in out and "encrypted: 40 images" in out     # default: masked for all 5 clinics
    rc, out = tool(*enc, tmp_path / "a.npz", "--peers", 0, 1, 2)            # set A: the 40 images are spent
    assert rc == 0 and "encrypted: 0 images" in out, out
    assert tool(*enc, tmp_path / "b.npz", "--peers", 0, 2, 3)[0] == 0      # clinic 1 dropped out: set B
    rc, out = tool(*enc, tmp_path / "a2.npz", "--peers", 0, 1, 2)          # back to A: two updates under A
    assert rc != 0 and "already sent a masked update" in out
    # the round completes with set B; clinic 0's update in it carries none of the images it sent before
    ups = [tmp_path / "b.npz"]
    for c in (2, 3):
        Xc, yc = _data(c + 1, 40)
        fc = tmp_path / f"f{c}.npz"
        np.savez(fc, X=Xc, y=yc)
        ups.append(tmp_path / f"u{c}.npz")
        assert tool("encrypt", "--dir", cons, "--state", st[c], "--features", fc, "--out", ups[-1],
                    "--peers", 0, 2, 3)[0] == 0
    shares = []
    for c in (0, 2, 3):
        shares.append(tmp_path / f"sh{c}.npz")
        rc, out = tool("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--active", 0, 2, 3,
                       "--out", shares[-1])
        assert rc == 0, out
    assert tool("apply", "--dir", cons, "--state", st[0], "--updates", *ups, "--shares", *shares)[0] == 0
    assert abs(np.trace(np.load(st[0] / "model.npz")["G"]) - 80) < 1e-3    # clinics 2 and 3 only
    # the spent images stay spent in the next round
    rc, out = tool(*enc, tmp_path / "next.npz", "--peers", 0, 2, 3)
    assert rc == 0 and "encrypted: 0 images" in out, out
    # --peers without pairwise masks
    c2 = tmp_path / "plain"
    assert tool("init", "--dir", c2, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 3, "--no-pairmask")[0] == 0
    _keyshares(c2, [tmp_path / f"p{c}" for c in range(3)])
    assert tool("combinekeys", "--dir", c2)[0] == 0
    rc, out = tool("encrypt", "--dir", c2, "--state", tmp_path / "p0", "--features", f, "--out",
                   tmp_path / "p.npz", "--peers", 0, 1, 2)
    assert rc != 0 and "only for threshold consortia with pairwise masks" in out


def test_a_repeated_round_does_not_isolate_a_clinic(tmp_path):
    """2-of-5: a deviating clinic decrypts round A, claims clinic 4 is offline and has the round repeated with the
    others. Because the images of a masked update are spent, the repeated updates of the honest clinics are empty
    and the difference of the two decrypted sums is the honest sum of A, not clinic 4's statistics (with the images
    sent again it would be clinic 4's statistics exactly)."""
    import re
    import shutil

    from core import mhe
    if not (mhe.available() and mhe.helper("pairmask")):
        pytest.skip("mhe is not built (python scripts/build_mhe.py)")
    cons = tmp_path / "cons"
    st = [tmp_path / f"s{c}" for c in range(5)]
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 5, "--threshold-t", 2)[0] == 0
    _keyshares(cons, st)
    assert tool("combinekeys", "--dir", cons)[0] == 0
    for c in range(5):
        assert tool("tshare", "--dir", cons, "--state", st[c])[0] == 0
    for c in range(5):
        assert tool("tcombine", "--dir", cons, "--state", st[c])[0] == 0
    files = []
    for c in range(5):
        X, y = _data(c + 1, 40)
        files.append(tmp_path / f"f{c}.npz")
        np.savez(files[-1], X=X, y=y)
    up_a = [tmp_path / f"A{c}.npz" for c in range(5)]
    for c in range(5):
        assert tool("encrypt", "--dir", cons, "--state", st[c], "--features", files[c], "--out", up_a[c],
                    "--peers", 0, 1, 2, 3, 4)[0] == 0
    att = tmp_path / "s0_copy"                     # the attacker's state before its share for A
    shutil.copytree(st[0], att)
    sh_a = []
    for c in (0, 1):                               # the one decrypting set of the sum: clinics 0 and 1
        sh_a.append(tmp_path / f"shA{c}.npz")
        assert tool("decshare", "--dir", cons, "--state", st[c], "--updates", *up_a, "--active", 0, 1,
                    "--out", sh_a[-1])[0] == 0
    assert tool("apply", "--dir", cons, "--state", st[0], "--updates", *up_a, "--shares", *sh_a)[0] == 0
    g_a = np.load(st[0] / "model.npz")["G"]
    # the repeated round: clinic 1 already issued a share for another sum of this round, so it is left out
    up_b = [tmp_path / f"B{c}.npz" for c in (0, 2, 3)]
    for c, u in zip((0, 2, 3), up_b):
        rc, out = tool("encrypt", "--dir", cons, "--state", att if c == 0 else st[c], "--features", files[c],
                       "--out", u, "--peers", 0, 2, 3)
        assert rc == 0 and int(re.search(r"encrypted: (\d+) images", out).group(1)) == 0, out
    sh_b = []
    for c, s in ((0, att), (2, st[2])):
        sh_b.append(tmp_path / f"shB{c}.npz")
        assert tool("decshare", "--dir", cons, "--state", s, "--updates", *up_b, "--active", 0, 2,
                    "--out", sh_b[-1])[0] == 0
    rc, out = tool("decshare", "--dir", cons, "--state", st[3], "--updates", *up_b, "--active", 0, 3,
                   "--out", tmp_path / "shB3.npz")
    assert rc != 0 and "may be decrypted only by clinics [0, 2]" in out
    assert tool("apply", "--dir", cons, "--state", att, "--updates", *up_b, "--shares", *sh_b)[0] == 0
    g_b = np.load(att / "model.npz")["G"]
    g = [client_stats(feature_map(_data(c + 1, 40)[0]), _data(c + 1, 40)[1], 3)[0] for c in range(5)]
    diff = g_a - g_b - g[0]
    assert np.abs(g_b).max() < 1e-3                                     # every repeated update is empty
    assert np.abs(diff - (g[1] + g[2] + g[3] + g[4])).max() < 1e-4      # the honest sum of round A
    assert np.abs(diff - g[4]).max() > 1.0                              # not clinic 4 alone


def _hndl_consortium(tmp_path, pq):
    """2-of-3 consortium through the tool, one round with all three clinics; returns paths."""
    cons = tmp_path / ("cons_pq" if pq else "cons_x")
    st = [tmp_path / f"{'q' if pq else 'x'}{c}" for c in range(3)]
    assert tool("init", "--dir", cons, "--classes", "a", "b", "c", "--dim", 16, "--scheme", "threshold",
                "--parties", 3, "--threshold-t", 2, *(["--pq"] if pq else []))[0] == 0
    _keyshares(cons, st)
    assert tool("combinekeys", "--dir", cons)[0] == 0
    if pq:
        for step in ("pqkey", "pqpair", "pqopen"):
            for c in range(3):
                rc, out = tool(step, "--dir", cons, "--state", st[c])
                assert rc == 0, out
    for step in ("tshare", "tcombine"):
        for c in range(3):
            rc, out = tool(step, "--dir", cons, "--state", st[c])
            assert rc == 0, out
    ups, data = [], []
    for c in range(3):
        X, y = _data(c + 1, 40)
        data.append((X, y))
        f = tmp_path / f"{'q' if pq else 'x'}f{c}.npz"
        np.savez(f, X=X, y=y)
        ups.append(tmp_path / f"{'q' if pq else 'x'}u{c}.npz")
        assert tool("encrypt", "--dir", cons, "--state", st[c], "--features", f, "--out", ups[-1],
                    "--peers", 0, 1, 2)[0] == 0
    shares = []
    for c in (0, 1):
        shares.append(tmp_path / f"{'q' if pq else 'x'}sh{c}.npz")
        rc, out = tool("decshare", "--dir", cons, "--state", st[c], "--updates", *ups, "--active", 0, 1,
                       "--out", shares[-1])
        assert rc == 0, out
    rc, out = tool("apply", "--dir", cons, "--state", st[2], "--updates", *ups, "--shares", *shares)
    assert rc == 0, out
    G = sum(client_stats(feature_map(X), y, 3)[0] for X, y in data)
    assert np.abs(np.load(st[2] / "model.npz")["G"] - G).max() < 1e-6
    return cons, st, ups, shares


def test_pq_layer_stops_harvest_now_decrypt_later(tmp_path):
    """--pq: a round through the tool equals plaintext statistics; an attacker with the recorded files and a
    clinic's X25519 private key (the simulated quantum break) opens neither a decryption share nor a Shamir share,
    while without --pq the same attacker opens the decryption shares and decrypts the sum (control); with the ML-KEM
    key as well it opens them (so the failure is due to ML-KEM)."""
    import shutil

    from core import he_files as hf
    from core import mhe
    if not (mhe.available() and mhe.helper("pairmask") and mhe.helper("pq")):
        pytest.skip("mhe / pq are not built (python scripts/build_mhe.py; python scripts/build_pq.py)")

    def fake(st, work, kem):
        os.makedirs(work)
        for f in ("mhe_party.txt", "mhe_box.key", "mhe_pins.json"):
            shutil.copy(st / f, work)
        if kem:
            shutil.copy(st / "mhe_pq.key", work)
        else:
            (work / "mhe_pq.key").write_bytes(os.urandom(64))
        return work

    def blob(path, name):
        p = path.parent / name
        p.write_bytes(hf.load_update(path)[0][0])
        return p

    # without the layer: one clinic's X25519 key opens the shares sealed for every clinic and gives the sum
    cons, st, ups, shares = _hndl_consortium(tmp_path, pq=False)
    assert not list(cons.glob("*.pq"))
    atk = fake(st[2], tmp_path / "atk_x", kem=False)
    cts = [blob(u, u.stem + ".ct") for u in ups]
    sm = tmp_path / "sum_x.ct"
    mhe.run("add", "-dir", cons, "-out", sm, *cts)
    out = tmp_path / "sum_x.f64"
    mhe.run("combinedec", "-dir", cons, "-state", atk, "-in", sm, "-out", out,
            *[blob(s, s.stem + ".bin") for s in shares])
    assert np.abs(mhe.read_vec(out)).max() < 1e3                       # the statistics: the sum is decrypted

    # with the layer
    cons, st, ups, shares = _hndl_consortium(tmp_path, pq=True)
    assert not list(cons.glob("mhe_tshare_*_to_*.bin"))               # no Shamir share under X25519 alone
    assert len(list(cons.glob("mhe_tshare_*_to_*.bin.pq"))) == 9
    atk = fake(st[2], tmp_path / "atk_q", kem=False)
    for s in shares:
        with pytest.raises(RuntimeError):
            mhe.run_helper("pq", "hopen", "-state", atk, "-in", blob(s, s.stem + ".bin"), "-out", tmp_path / "o.bin")
    with pytest.raises(RuntimeError):
        mhe.run_helper("pq", "hopen", "-state", atk, "-in", cons / "mhe_tshare_0_to_2.bin.pq", "-out",
                       tmp_path / "t.bin")
    full = fake(st[2], tmp_path / "atk_full", kem=True)                 # control: ML-KEM broken too
    mhe.run_helper("pq", "hopen", "-state", full, "-in", blob(shares[0], "c0.bin"), "-out", tmp_path / "c0.open")
    mhe.run_helper("pq", "hopen", "-state", full, "-in", cons / "mhe_tshare_0_to_2.bin.pq", "-out",
                   tmp_path / "ct.open")
