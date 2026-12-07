"""End-to-end tests of apps/clinic_masked.py (the masked solve as a tool): separate processes exchanging files.

One consortium (3 clinics, 16-d features, 3 classes) runs several rounds: honest rounds must give the plaintext LDA
of all data so far; deviating clinics and a deviating server are tried in between and must be refused."""
import hashlib
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, lda_weights  # noqa: E402

D, K, NC = 16, 3, 3

pytestmark = pytest.mark.skipif(not (mhe.available() and mhe.helper("pairmask") and mhe.helper("msolve")),
                                reason="mhe, pairmask, msolve are not built (scripts/build_mhe.py, build_helpers.py)")


def run(tool, *args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", tool), *map(str, args)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


def ok(tool, *args):
    rc, out = run(tool, *args)
    assert rc == 0, out
    return out


def _keys(base, n, pq=False):
    """init, keyshare and pin (Ed25519 and, with --pq, ML-DSA fingerprints exchanged out of band), combinekeys."""
    cons, states = base / "cons", [base / f"s{i}" for i in range(n)]
    ok("clinic_masked.py", "init", "--dir", cons, "--classes", "a", "b", "c", "--parties", n, "--dim", D,
       *(["--pq"] if pq else []))
    fps, gps = [], []
    for i, st in enumerate(states):
        out = ok("clinic_masked.py", "keyshare", "--dir", cons, "--state", st, "--party", i)
        fps.append(re.search(r"fingerprint ([0-9a-f]{16})", out).group(1))
        if pq:
            gps.append(re.search(r"ML-DSA fingerprint ([0-9a-f]{16})", out).group(1))
    for st in states:
        ok("clinic_masked.py", "pin", "--dir", cons, "--state", st, "--fingerprints", *fps,
           *(["--mldsa-fingerprints", *gps] if pq else []))
    ok("clinic_tool.py", "combinekeys", "--dir", cons)
    return cons, states


def _setup(base, n, pq=False):
    cons, states = _keys(base, n, pq)
    if pq:
        for step in ("pqkey", "pqpair", "pqopen"):
            for st in states:
                ok("clinic_masked.py", step, "--dir", cons, "--state", st)
    for st in states:
        ok("clinic_masked.py", "rotkey", "--dir", cons, "--state", st)
    ok("clinic_masked.py", "rotcombine", "--dir", cons)
    return cons, states


class Fed:
    """A consortium and the plaintext sums of its completed rounds."""

    def __init__(self, base, n=NC, pq=False):
        self.base, self.n = base, n
        self.cons, self.states = _setup(base, n, pq)
        self.srv = base / "srv"
        self.G, self.C, self.N = np.zeros((D, D)), np.zeros((D, K)), np.zeros(K)
        self.mu = np.random.default_rng(0).normal(size=(K, D)) * 2

    def data(self, seed, classes=K, n=40):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, classes, n)
        return self.mu[y] + rng.normal(size=(n, D)), y

    def encrypt(self, r, seed, classes=K):
        sums = []
        for i, st in enumerate(self.states):
            X, y = self.data(1000 * r + 10 * seed + i, classes)
            f = self.base / f"f{r}_{i}.npz"
            np.savez(f, X=X, y=y)
            ok("clinic_masked.py", "encrypt", "--dir", self.cons, "--state", st, "--round", r, "--features", f)
            G, C = client_stats(feature_map(X), y, K)
            sums.append((G, C, np.bincount(y, minlength=K)))
        return sums

    def server(self, r):
        return run("clinic_masked.py", "server", "--dir", self.cons, "--server-state", self.srv, "--round", r)

    def advance(self, i, *extra):
        return run("clinic_masked.py", "advance", "--dir", self.cons, "--state", self.states[i], *extra)

    def drive(self, r, passes=10):
        """Alternate server and clinic steps until every clinic is done; returns the outputs of the last pass."""
        for _ in range(passes):
            outs = [self.server(r)] + [self.advance(i) for i in range(self.n)]
            if any(rc != 0 for rc, _ in outs):
                return outs
            if all(f"round {r} done" in o or f"model of round {r}" in o for _, o in outs[1:]):
                return outs
        raise AssertionError("round did not finish")

    def commit(self, sums):
        for G, C, N in sums:
            self.G, self.C, self.N = self.G + G, self.C + C, self.N + N

    def check_model(self):
        W_ref, b_ref = lda_weights(self.G, self.C, self.N, shrink=0.1)
        fin = np.isfinite(b_ref)
        Xt = feature_map(self.data(99, n=3000)[0])
        models = [np.load(st / "masked_model.npz") for st in self.states]
        for m in models:
            assert np.array_equal(m["W"], models[0]["W"]) and np.array_equal(m["b"], models[0]["b"])
        W, b = models[0]["W"], models[0]["b"]
        assert np.array_equal(np.isfinite(b), fin)
        assert np.abs(W - W_ref).max() <= 1e-6 * np.abs(W_ref).max()
        assert np.abs(b[fin] - b_ref[fin]).max() <= 1e-4
        assert ((Xt @ W + b).argmax(1) == (Xt @ W_ref + b_ref).argmax(1)).all()


@pytest.fixture(scope="module")
def fed(tmp_path_factory):
    f = Fed(tmp_path_factory.mktemp("masked"))
    sums = f.encrypt(1, 0, classes=2)                  # class c appears only in a later round
    outs = f.drive(1)
    assert all(rc == 0 for rc, _ in outs), outs
    f.commit(sums)
    f.check_model()
    return f


def test_masked_solve_equals_the_plaintext_lda(fed):
    """Round 1 (two classes, checked in the fixture) and round 2 (all three): every clinic obtains the LDA of all
    data so far; a class without images stays out of the model."""
    m = np.load(fed.states[0] / "masked_model.npz")
    assert np.isinf(m["b"][2])
    sums = fed.encrypt(2, 0)
    outs = fed.drive(2)
    assert all(rc == 0 for rc, _ in outs), outs
    fed.commit(sums)
    fed.check_model()
    rc, out = fed.server(2)
    assert rc == 0 and "complete" in out


def _detenc_forgery(fed, r, name, X, clinic=2):
    """Clinic `clinic` replaces its deterministic encryption of `name` by an encryption of X, properly signed."""
    from apps import clinic_masked as CM
    cons = fed.cons
    rd = fed.cons / "rounds" / str(r)
    B, slots = 128, 8192
    mhe.write_vec(str(fed.base / "x.f64"), CM.pack_cols(X, B, slots))
    mhe.run_helper("msolve", "detenc", "-dir", cons, "-in", fed.base / "x.f64", "-seed", "ab" * 32,
                   "-out", fed.base / "x.ct")
    mhe.run("sign", "-state", fed.states[clinic], "-in", fed.base / "x.ct",
            "-context", f"masked-{name}|party={clinic}|round={r}", "-out", fed.base / "x.sig")
    hf.save_update(str(rd / f"{name}_{clinic}.npz"), [(fed.base / "x.ct").read_bytes(),
                                                       (fed.base / "x.sig").read_bytes()],
                   {"step": name, "round": r, "party": clinic})


def test_a_clinic_cannot_substitute_z_or_the_shift(fed):
    """A clinic that encrypts another Z (unit vectors: S times them would reveal columns of S) or another shift is
    caught by the server, which multiplies only a ciphertext that all clinics produced identically."""
    for r, name in ((3, "z"), (4, "lam")):
        fed.encrypt(r, 1)
        for _ in range(8):
            fed.server(r)
            for i in range(fed.n):
                fed.advance(i)
            if all((fed.cons / "rounds" / str(r) / f"{name}_{i}.npz").exists() for i in range(fed.n)):
                break
        X = np.zeros((D, K))
        X[:K, :K] = np.eye(K)
        _detenc_forgery(fed, r, name, X if name == "z" else np.eye(D) * 1e-6)
        rc, out = fed.server(r)
        assert rc != 0 and f"encryptions of {name} differ" in out, out
        assert not (fed.cons / "rounds" / str(r) / ("sz.npz" if name == "z" else "mv.npz")).exists()


def test_a_clinic_cannot_have_its_own_product_decrypted(fed):
    """x1 and x2 are computed by every clinic from the encrypted sums; a clinic that computes P C with P = I (which
    would reveal C) cannot get it decrypted: the others' shares are for their own, identical ciphertext."""
    fed.encrypt(5, 2)
    for _ in range(8):
        fed.server(5)
        for i in range(fed.n):
            fed.advance(i)
        if all((fed.cons / "rounds" / "5" / f"sh_x1_{i}.npz").exists() for i in range(fed.n)):
            break
    import argparse

    from apps import clinic_masked as CM
    st2 = fed.states[2]
    a = argparse.Namespace(dir=str(fed.cons), state=str(st2))
    p, sha = CM._local_matmul(a, CM._mcons(a), 5, np.eye(D), "evil")
    # clinic 2 publishes a share of its own product, labelled with its digest
    mhe.run("decshare", "-dir", fed.cons, "-state", st2, "-in", p, "-out", fed.base / "evil.bin", "-seal")
    hf.save_update(str(fed.cons / "rounds" / "5" / "sh_x1_2.npz"), [(fed.base / "evil.bin").read_bytes()],
                   {"step": "x1", "round": 5, "ct_sha256": sha, "party": 2, "pq": False})
    rc, out = fed.advance(0)
    assert rc != 0 and "share of another ciphertext" in out, out


def test_cancelled_update_is_refused_and_the_next_round_works(fed):
    """A deviating clinic submits own - ct_1 (ciphertext cancellation): the counts decrypt to noise, every clinic
    abandons the round, and a new round (with new images) gives the LDA of the completed rounds plus the new one."""
    if not mhe.helper("cancel"):
        pytest.skip("mhe/cancel is not built")
    fed.encrypt(6, 3)
    rd = fed.cons / "rounds" / "6"
    b1, _ = hf.load_update(str(rd / "upd_1.npz"))
    b2, m2 = hf.load_update(str(rd / "upd_2.npz"))
    (fed.base / "own.ct").write_bytes(b2[0])
    (fed.base / "c1.ct").write_bytes(b1[0])
    mhe.run_helper("cancel", "-dir", fed.cons, "-own", fed.base / "own.ct", "-out", fed.base / "forged.ct",
                   fed.base / "c1.ct")
    mhe.run("sign", "-state", fed.states[2], "-in", fed.base / "forged.ct", "-context", "update|party=2|round=6",
            "-out", fed.base / "forged.sig")
    hf.save_update(str(rd / "upd_2.npz"), [(fed.base / "forged.ct").read_bytes(),
                                           (fed.base / "forged.sig").read_bytes()], m2)
    forged_sha = hashlib.sha256((fed.base / "forged.ct").read_bytes()).hexdigest()
    (fed.states[2] / "masked_update_6.txt").write_text(forged_sha)
    fed.drive(6)
    outs = [fed.advance(i) for i in range(fed.n)]
    assert all(rc != 0 and "do not decrypt to the masked solve" in o for rc, o in outs), outs
    sums = fed.encrypt(7, 4)
    outs = fed.drive(7)
    assert all(rc == 0 for rc, _ in outs), outs
    fed.commit(sums)
    fed.check_model()


def test_server_passing_off_an_unmasked_matrix_is_detected(fed):
    """A server that sends G + (c/a) I itself as the 'masked' matrix (no R, S) is detected: the clinics refuse the
    symmetric matrix. (They have seen it: the masks protect only against a server that follows the protocol.)"""
    from apps import clinic_masked as CM
    fed.encrypt(8, 5)
    for _ in range(8):
        fed.server(8)
        for i in range(fed.n):
            fed.advance(i)
        if all((fed.cons / "rounds" / "8" / f"lam_{i}.npz").exists() for i in range(fed.n)):
            break
    rd = fed.cons / "rounds" / "8"
    lam = hf.load_update(str(rd / "lam_0.npz"))[0][0]
    (fed.base / "lam.ct").write_bytes(lam)
    G, C, _ = CM._parts(str(fed.srv / "cum_pending.ct"), {"feature_dim": D, "classes": ["a", "b", "c"],
                                                         "masked_solve": {"block": 128, "slots": 8192}})
    CM.write_cts(str(fed.base / "g.ct"), G, 8192)
    mhe.run("add", "-dir", fed.cons, "-out", fed.base / "gl.ct", fed.base / "g.ct", fed.base / "lam.ct")
    # the same operations and scales as an honest server, with R = S = I
    mhe.write_vec(str(fed.base / "I.f64"), np.eye(D).ravel())
    CM.write_cts(str(fed.base / "c.ct"), C, 8192)
    for src, dst in (("gl", "m1"), ("c", "v1")):
        mhe.run("matmul", "-dir", fed.cons, "-mat", fed.base / "I.f64", "-dim", D, "-in", fed.base / f"{src}.ct",
                "-out", fed.base / f"{dst}.ct", "-block", 128, "-logscale", 50)
    mhe.run("colmix", "-dir", fed.cons, "-mat", fed.base / "I.f64", "-rows", D, "-cols", D, "-dim", D,
            "-in", fed.base / "m1.ct", "-out", fed.base / "m2.ct", "-block", 128, "-logscale", 35)
    CM.write_cts(str(fed.base / "mv.ct"), CM.read_cts(str(fed.base / "m2.ct"))[1]
                 + CM.read_cts(str(fed.base / "v1.ct"))[1], 8192)
    blob = (fed.base / "mv.ct").read_bytes()
    hf.save_update(str(rd / "mv.npz"), [blob], {"step": "mv", "round": 8, "ct_sha256": hashlib.sha256(blob).hexdigest(),
                                                "lam_sha256": hashlib.sha256(lam).hexdigest()})
    outs = [fed.advance(i) for i in range(fed.n)] + [fed.advance(i) for i in range(fed.n)]
    assert any(rc != 0 and "masked matrix refused" in o for rc, o in outs), outs


def test_replayed_updates_and_reused_round_numbers_are_refused(fed):
    rd9 = fed.cons / "rounds" / "9"
    rd9.mkdir(parents=True, exist_ok=True)
    for i in range(fed.n):                               # the server replays round 2's updates as round 9
        shutil.copy(fed.cons / "rounds" / "2" / f"upd_{i}.npz", rd9 / f"upd_{i}.npz")
    rc, out = fed.server(9)
    assert rc != 0 and "round 2 in the folder of round 9" in out, out
    X, y = fed.data(5)
    np.savez(fed.base / "f.npz", X=X, y=y)
    rc, out = run("clinic_masked.py", "encrypt", "--dir", fed.cons, "--state", fed.states[0], "--round", 2,
                  "--features", fed.base / "f.npz")
    assert rc != 0 and "used once" in out, out


def _craft_update(fed, r, i, v):
    """Clinic i submits an encryption of the vector v of its choice (masked and signed like an honest update)."""
    from apps import clinic_masked as CM
    rd = fed.cons / "rounds" / str(r)
    rd.mkdir(parents=True, exist_ok=True)
    ct = fed.base / f"craft{r}.ct"
    mhe.write_vec(str(fed.base / "craft.f64"), v)
    mhe.run("encrypt", "-dir", fed.cons, "-in", fed.base / "craft.f64", "-out", ct)
    mhe.run_helper("pairmask", "-dir", fed.cons, "-state", fed.states[i], "-round", r,
                   "-peers", ",".join(map(str, range(fed.n))), "-in", ct, "-out", ct)
    mhe.run("sign", "-state", fed.states[i], "-in", ct, "-context", f"update|party={i}|round={r}",
            "-out", fed.base / "craft.sig")
    hf.save_update(str(rd / f"upd_{i}.npz"), [ct.read_bytes(), (fed.base / "craft.sig").read_bytes()],
                   {"scheme": "threshold", "masked_solve": True, "party": i, "round": r, "n_floats": len(v),
                    "feature_dim": D, "n_classes": K, "dp": None})
    st = fed.states[i]
    with open(st / "masked_rounds.txt", "a") as fh:
        fh.write(f"{r}\n")
    (st / f"masked_update_{r}.txt").write_text(hashlib.sha256(ct.read_bytes()).hexdigest())
    np.savez(st / f"masked_own_{r}.npz", G=np.zeros((D, D)), C=np.zeros((D, K)), N=np.zeros(K))
    return CM


def test_isolating_empty_rounds_and_negative_counts_are_refused(fed):
    """Partial defences against a deviating participant. (1) All other clinics send empty updates while clinic 0
    sends images: clinic 0 refuses the round (its update would be decrypted alone, up to the masks). (2) A clinic
    encrypts negative counts (to cancel others' classes): the counts fall below the previous total plus a clinic's
    own, every honest clinic refuses."""
    X, y = fed.data(1234)
    np.savez(fed.base / "f10.npz", X=X, y=y)
    ok("clinic_masked.py", "encrypt", "--dir", fed.cons, "--state", fed.states[0], "--round", 10,
       "--features", fed.base / "f10.npz")
    for i in (1, 2):
        ok("clinic_masked.py", "encrypt", "--dir", fed.cons, "--state", fed.states[i], "--round", 10, "--empty")
    outs = fed.drive(10)
    assert outs[1][0] != 0 and "this clinic's update would be (nearly) isolated" in outs[1][1], outs
    # (2) clinic 2 sends counts -1000 for class a, the others honest images
    for i in (0, 1):
        X, y = fed.data(2000 + i)
        np.savez(fed.base / f"f11_{i}.npz", X=X, y=y)
        ok("clinic_masked.py", "encrypt", "--dir", fed.cons, "--state", fed.states[i], "--round", 11,
           "--features", fed.base / f"f11_{i}.npz")
    from apps import clinic_masked as CM
    B, slots = 128, 8192
    cnt = np.zeros(slots)
    cnt[0] = -1000.0
    v = np.concatenate([CM.pack_cols(np.zeros((D, D)), B, slots), CM.pack_cols(np.zeros((D, K)), B, slots), cnt])
    _craft_update(fed, 11, 2, v)
    refused, log = set(), []
    for _ in range(4):                                   # the deviating clinic stops first; the others go on
        fed.server(11)
        fed.advance(2)                                   # the deviating clinic issues its share, then stops
        for i in (0, 1):
            rc, o = fed.advance(i)
            log.append(o)
            if rc != 0 and "negative counts" in o:
                refused.add(i)
        if refused == {0, 1}:
            break
    assert refused == {0, 1}, " | ".join(log)


def test_poisoned_round_is_not_adopted_by_a_clinic_with_hold_out_images(fed):
    """Clinic 2 submits many images with permuted labels (label-flipping poisoning; positive counts, so the checks
    above pass). The joint model is worse on clinic 0's own correctly labelled hold-out images than clinic 0's own
    LDA, so clinic 0 keeps its own model; clinic 1, without hold-out images, adopts the poisoned one."""
    for i in (0, 1):
        X, y = fed.data(3000 + i)
        np.savez(fed.base / f"f12_{i}.npz", X=X, y=y)
        ok("clinic_masked.py", "encrypt", "--dir", fed.cons, "--state", fed.states[i], "--round", 12,
           "--features", fed.base / f"f12_{i}.npz")
    X, y = fed.data(3002, n=600)
    np.savez(fed.base / "f12_2.npz", X=X, y=(y + 1) % K)
    ok("clinic_masked.py", "encrypt", "--dir", fed.cons, "--state", fed.states[2], "--round", 12,
       "--features", fed.base / "f12_2.npz")
    Xh, yh = fed.data(4000, n=300)
    np.savez(fed.base / "hold0.npz", X=Xh, y=yh)
    for _ in range(10):
        outs = [fed.server(12), fed.advance(0, "--holdout", fed.base / "hold0.npz"), fed.advance(1), fed.advance(2)]
        assert all(rc == 0 for rc, _ in outs), outs
        if all("round 12 done" in o or "model of round 12" in o for _, o in outs[1:]):
            break
    m0, m1 = np.load(fed.states[0] / "masked_model.npz"), np.load(fed.states[1] / "masked_model.npz")
    assert str(m0["source"]) == "local" and str(m1["source"]) == "joint"
    assert float(m0["holdout_acc_joint"]) < float(m0["holdout_acc_local"]) - 0.02
    assert np.array_equal(m0["W_joint"], m1["W"])


def test_substituted_keys_are_refused_and_ml_dsa_stops_a_forged_ed25519_key(tmp_path):
    """(1) The server puts the public key of its own secret in place of the collective key: encrypt refuses.
    (2) An attacker who can forge Ed25519 signatures (modelled by giving it clinic 1's Ed25519 signing key)
    replaces clinic 1's box key, so that shares sealed for clinic 1 would open for it: the Ed25519 check alone
    accepts the forged key, the hybrid check refuses it for lack of clinic 1's ML-DSA signature."""
    if not (mhe.helper("pq") and mhe.helper("sig")):
        pytest.skip("mhe/pq or mhe/sig is not built")
    cons, states = _keys(tmp_path, 2, pq=True)
    for st in states:
        ok("clinic_masked.py", "pqkey", "--dir", cons, "--state", st)
    good = (cons / "mhe_cpk.bin").read_bytes()
    evil = tmp_path / "evil"
    evil.mkdir()
    import json
    pj = json.loads((cons / "mhe_params.json").read_text())
    pj["parties"], pj["threshold"] = 1, 1
    (evil / "mhe_params.json").write_text(json.dumps(pj))
    mhe.run("keyshare", "-dir", evil, "-state", tmp_path / "evs", "-party", 0)
    mhe.run("combinekeys", "-dir", evil)
    (cons / "mhe_cpk.bin").write_bytes((evil / "mhe_cpk.bin").read_bytes())
    X, y = np.random.default_rng(0).normal(size=(20, D)), np.arange(20) % K
    np.savez(tmp_path / "f.npz", X=X, y=y)
    rc, out = run("clinic_masked.py", "encrypt", "--dir", cons, "--state", states[1], "--round", 1,
                  "--features", tmp_path / "f.npz")
    assert rc != 0 and "INVALID collective public key" in out, out
    (cons / "mhe_cpk.bin").write_bytes(good)
    # (2) forged box key of clinic 1, signed with clinic 1's Ed25519 key
    (cons / "mhe_box_1.pub").write_bytes((evil / "mhe_box_0.pub").read_bytes())
    mhe.run("sign", "-state", states[1], "-in", cons / "mhe_box_1.pub", "-context", "box|party=1",
            "-out", cons / "mhe_box_1.sig")
    assert "valid" in mhe.run("verify", "-dir", cons, "-state", states[0], "-party", 1, "-in", cons / "mhe_box_1.pub",
                              "-context", "box|party=1", "-sig", cons / "mhe_box_1.sig")
    rc, out = run("clinic_masked.py", "pqpair", "--dir", cons, "--state", states[0])
    assert rc != 0 and "INVALID mhe_box_1.pub" in out and "ML-DSA" in out, out


def test_post_quantum_layer(tmp_path):
    if not mhe.helper("pq"):
        pytest.skip("mhe/pq is not built")
    f = Fed(tmp_path, n=2, pq=True)
    sums = f.encrypt(1, 0)
    outs = f.drive(1)
    assert all(rc == 0 for rc, _ in outs), outs
    f.commit(sums)
    f.check_model()
    sh = hf.load_update(str(f.cons / "rounds" / "1" / "sh_mv_0.npz"))[1]
    assert sh["pq"] is True
    bl, meta = hf.load_update(str(f.cons / "rounds" / "1" / "upd_0.npz"))
    assert len(bytes.fromhex(meta["mldsa"])) == 3309                        # hybrid signature of the update
    assert len(hf.load_update(str(f.cons / "rounds" / "1" / "z_0.npz"))[0]) == 3
    assert len(hf.load_update(str(f.cons / "rounds" / "1" / "done_0.npz"))[0]) == 2
    # an update whose ML-DSA signature is removed is refused (the Ed25519 one alone is not enough)
    rd2 = f.cons / "rounds" / "2"
    f.encrypt(2, 1)
    bl, meta = hf.load_update(str(rd2 / "upd_1.npz"))
    del meta["mldsa"]
    hf.save_update(str(rd2 / "upd_1.npz"), bl, meta)
    rc, out = f.server(2)
    assert rc != 0 and "no ML-DSA signature of clinic 1" in out, out
