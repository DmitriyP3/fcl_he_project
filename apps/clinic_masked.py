#!/usr/bin/env python3
"""The masked solve of the paper as a tool: after every round the clinics obtain the LDA model of all data so far
(shrinkage 0.1, equal priors; core.analytic.lda_weights) while the summed statistics G = sum f f^T, C = sum f y^T
stay encrypted.

The steps and the decrypted values are those of experiments/masked_solve_twosided_check.py, whose releases
experiments/attack_suite.py attacked: per round r, with the cumulative sums of all completed rounds plus round r,
    counts   N (K values)                                  ciphertext computed by every clinic itself
    qc       Q C, Q a fresh secret Haar matrix -> tau       server
    mv       M = R (G + (c/a) I) S / k and V = R C / k       server; R, S fresh secret Haar matrices
    sz       S Z / s with Z = M^-1 V, so W1 = A^-1 mu        server
    x1, x2   W1^T C and W^T C (K x K) -> Woodbury, biases    computed by every clinic itself
Two inputs of the server come from the clinics: the shift (c/a) I / k, which depends on N and tau, and Z. Each is
encrypted by every clinic with randomness derived from the value, the round and the consortium (mhe/msolve detenc):
the server uses it only if the encryptions of all clinics are identical byte for byte, so no clinic can substitute
another plaintext (with Z of its choice it would learn S, and with S more of G). Clinics issue a share of a
ciphertext they computed themselves only if it is byte for byte their own, and of a server ciphertext only once per
round and step. The masks protect the sums only if the server keeps Q, R and S secret and does not collude with a
clinic (the paper's threat model); the clinics cannot check this.

Everything a clinic computes and then encrypts deterministically or multiplies into a ciphertext (the shift, Z, W1,
W) is computed with elementwise IEEE operations and exactly rounded sums only (no BLAS / LAPACK, whose last bits
depend on the build and the number of threads), so clinics on different machines agree byte for byte; the values
are then rounded to a relative grid of 2^-45 (exact at the plaintext scale 2^50 of matmul).

Same consortium machinery as apps/clinic_tool.py (threshold CKKS, pinned signing keys, pairwise masks, optional
hybrid X25519 + ML-KEM layer); clinic_tool.py itself is not changed. Key authentication (apps/key_auth.py) is always
on: keyshare runs in a private folder, signs the key share and records the consortium description; before a clinic
encrypts or issues a share it verifies every clinic's key share and box key against the pinned keys and recombines
the collective public key itself (a server that substituted its own key would otherwise decrypt every round's sum).
With --pq the clinics also sign with ML-DSA-65 (hybrid Ed25519 + ML-DSA: key material, updates, the deterministic
encryptions and the receipts), so the post-quantum layer does not rest on Ed25519 alone. N-of-N only (the rotation
keys need every clinic). Ring degree 2^14, so that log QP = 218 is within the post-quantum 128-bit bound of the HE
standard (411); mhe setup alone gives 2^13 (classical bound only).

A deviating clinic can still submit statistics of its choice (poisoning) and clinics can submit empty updates. Three
checks limit this, none closes it:
  counts    the decrypted class counts of a round must be at least the previous total plus this clinic's own counts
            (negative or cancelling counts are refused);
  others    a clinic that contributes images refuses a round in which the other clinics together add fewer than
            --min-others images (default 1: all others empty would isolate its update); fabricated plausible
            statistics pass;
  accept    advance --holdout F.npz: a clinic keeps the joint model only if its accuracy on the clinic's own labelled
            hold-out images is not below the LDA of the clinic's own data by more than --tolerance; otherwise it
            uses its own model (poisoning cannot make it worse off than alone on its own data, up to the tolerance
            and the hold-out's sampling error; subtle or targeted poisoning is not detected).

Setup:
    python apps/clinic_masked.py init        --dir cons --classes A B C --parties 3 [--pq]
    python apps/clinic_masked.py keyshare    --dir cons --state sA --party 0        # every clinic; prints fingerprints
    python apps/clinic_masked.py pin         --dir cons --state sA --fingerprints f0 f1 f2 [--mldsa-fingerprints g0 ..]
    python apps/clinic_tool.py   combinekeys --dir cons
    [python apps/clinic_masked.py pqkey / pqpair / pqopen --dir cons --state sA]  # with --pq, every clinic
    python apps/clinic_masked.py rotkey      --dir cons --state sA                 # every clinic
    python apps/clinic_masked.py rotcombine  --dir cons
Round r (the coordinator announces r; every round number is used once). All files of the round are in
cons/rounds/<r>/, which the server relays:
    python apps/clinic_masked.py encrypt --dir cons --state sA --round r --features A.npz    # every clinic
    then, until every clinic reports 'done':
    python apps/clinic_masked.py server  --dir cons --server-state srv --round r
    python apps/clinic_masked.py advance --dir cons --state sA [--holdout val.npz]           # every clinic
    python apps/clinic_masked.py evaluate --dir cons --state sA --features test.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "apps"))

import clinic_tool as CT  # noqa: E402
import key_auth as KA  # noqa: E402

from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, lda_weights  # noqa: E402
from core.masks import check_masked_matrix, haar_orthogonal  # noqa: E402
from core.profile import FEATURE_DIM  # noqa: E402

LOG_SCALE, LS_MATMUL, LS_COLMIX = 80, 50, 35     # as masked_solve_twosided_check.py: 80 + 50 + 35 <= log Q = 180
SHRINK = 0.1                                     # LDA shrinkage, as decrypt_model_privacy.SHRINK and lda_weights
GRID = 2.0 ** -45                                # values a clinic encrypts or multiplies are rounded to this grid
#                                                  (relative to a power of two; exact at the matmul scale 2^50);
#                                                  2^-26 cost up to 6e-4 in W through the Woodbury step
MAX_ABS = 1e3                                    # decrypted values of an honest round stay far below; a sum that
#                                                  still carries pairwise masks decodes to values of order 1e6
LOGN = 14
MAX_RATIO = 20                                   # total images <= MAX_RATIO * n_scale: G / n_scale has entries <= 20,
#                                                  R G S at most 400 x that, within the 2^14 left of Q = 2^180 after
#                                                  the scales 80 + 50 + 35; a needlessly large n_scale costs precision,
#                                                  since key switching adds noise of fixed size (about 2^-42 at 2^80)
STEPS = ("counts", "qc", "mv", "sz", "x1", "x2")


# ---------------------------------------------------------------- files and layout

def _msolve(*args):
    if not mhe.helper("msolve"):
        raise SystemExit("build the masked-solve helper first: python scripts/build_helpers.py")
    return mhe.run_helper("msolve", *args)


def _mcons(a):
    if getattr(a, "state", None):
        KA.check_description(a.dir, a.state)
    cons = CT._cons(a)
    if not cons.get("masked_solve"):
        raise SystemExit("this consortium was not created by clinic_masked.py init")
    return cons


def _keys(a, cons, cpk=True):
    """Key material of all clinics verified before use (apps/key_auth.py)."""
    if not KA.check(a.dir, a.state, cons, pq=CT._pqon(cons), cpk=cpk):
        raise SystemExit("this clinic's state has no key-authentication record: run clinic_masked.py keyshare")


def _mldsa_sign(a, cons, path, context):
    return [KA.sign_blob(a.state, path, context)] if KA.pqsig(cons) else []


def _mldsa_verify(a, cons, q, path, context, blobs, k):
    """ML-DSA signature blobs[k] of clinic q on path (consortium with hybrid signatures)."""
    if not KA.pqsig(cons):
        return
    if len(blobs) <= k:
        raise SystemExit(f"{path}: no ML-DSA signature of clinic {q}")
    try:
        KA.verify_blob(a.dir, a.state, q, path, context, blobs[k])
    except RuntimeError as e:
        raise SystemExit(f"INVALID ML-DSA signature of clinic {q} ({context}): {str(e).strip()}") from e


def _layout(cons):
    ms = cons["masked_solve"]
    d, K, B, slots = cons["feature_dim"], len(cons["classes"]), ms["block"], ms["slots"]
    per = slots // B
    return d, K, B, slots, -(-d // per), -(-K // per)      # ciphertexts of the G part and of the C part


def pack_cols(X, B, slots):
    """d x m matrix -> vector: column j in slots j*B .. j*B+d-1 (zero-padded), whole ciphertexts of `slots`."""
    d, m = X.shape
    v = np.zeros(-(-m // (slots // B)) * slots)
    for j in range(m):
        v[j * B:j * B + d] = X[:, j]
    return v


def unpack_cols(v, d, m, B):
    return np.stack([v[j * B:j * B + d] for j in range(m)], axis=1)


def read_cts(path):
    """mhe ciphertext file -> (n_floats, [ciphertext bytes])."""
    b = CT._read(path)
    nf, cnt = struct.unpack_from("<QI", b, 0)
    o, out = 12, []
    for _ in range(cnt):
        (n,) = struct.unpack_from("<Q", b, o)
        out.append(b[o + 8:o + 8 + n])
        o += 8 + n
    if o != len(b):
        raise SystemExit(f"{path}: not a ciphertext file")
    return nf, out


def write_cts(path, blobs, slots):
    with open(path, "wb") as f:
        f.write(struct.pack("<QI", len(blobs) * slots, len(blobs)))
        for x in blobs:
            f.write(struct.pack("<Q", len(x)) + x)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _rdir(a, r):
    return os.path.join(a.dir, "rounds", str(r))


def _dsolve(A, B):
    """A^-1 B by Gaussian elimination with partial pivoting, using elementwise IEEE operations only: the same bits on
    every machine (np.linalg.solve depends on the LAPACK / BLAS build and the number of threads)."""
    A = np.array(A, dtype=np.float64)
    B = np.array(B, dtype=np.float64).reshape(A.shape[0], -1)
    n = A.shape[0]
    T = np.concatenate([A, B], axis=1)
    for i in range(n):
        p = i + int(np.argmax(np.abs(T[i:, i])))
        if T[p, i] == 0.0:
            raise SystemExit("singular matrix; the round is abandoned")
        if p != i:
            T[[i, p]] = T[[p, i]]
        f = T[i + 1:, i] / T[i, i]
        T[i + 1:, i:] -= f[:, None] * T[i, i:][None, :]
    X = np.zeros((n, T.shape[1] - n))
    for i in range(n - 1, -1, -1):
        X[i] = T[i, n:] / T[i, i]
        T[:i, n:] -= T[:i, i][:, None] * X[i][None, :]
    return X


def _quant(X):
    """X = q * s with s a power of two and q on GRID in [-1, 1]; returns (q, s)."""
    m = float(np.abs(X).max())
    s = 2.0 ** math.ceil(math.log2(m)) if m > 0 else 1.0
    return np.round(X / s / GRID) * GRID, s


# ---------------------------------------------------------------- setup

def cmd_init(a):
    if a.parties < 2 or len(set(a.classes)) != len(a.classes) or len(a.classes) < 2:
        raise SystemExit("--parties >= 2 and at least two distinct classes are required")
    if a.pq and not (mhe.helper("pq") and mhe.helper("sig")):
        raise SystemExit("--pq: build the post-quantum layer first (python scripts/build_pq.py, build_helpers.py)")
    os.makedirs(a.dir, exist_ok=True)
    mhe.run("setup", "-dir", a.dir, "-parties", a.parties, "-solve", "-logscale", LOG_SCALE)
    print("  " + _msolve("params", "-dir", a.dir, "-logn", LOGN))
    with open(os.path.join(a.dir, "mhe_params.json"), encoding="utf-8") as f:
        slots = json.load(f)["slots"]
    B = max(128, 1 << max(0, (a.dim - 1).bit_length()))     # one column per block of B >= d slots
    if slots % B:
        raise SystemExit(f"feature dimension {a.dim} too large for {slots} slots")
    cons = {"classes": a.classes, "feature_dim": a.dim, "lam": None, "scheme": "threshold",
            "parties": a.parties, "threshold_t": a.parties, "pairmask": True, "pq": bool(a.pq),
            "pqsig": bool(a.pq), "min_others": a.min_others,
            "backbone": CT.BACKBONE + " (timm, frozen)", "channels": a.channels,
            "downscale_to_28": bool(a.downscale28),
            "masked_solve": {"block": B, "slots": slots, "logN": LOGN, "n_scale": a.n_scale, "shrink": SHRINK},
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.dir, "consortium.json"), "w", encoding="utf-8") as f:
        json.dump(cons, f, indent=2, ensure_ascii=False)
    print(f"masked-solve consortium: {a.parties} clinics (all needed), {len(a.classes)} classes, {a.dim}-d "
          f"features, N = 2^{LOGN}; next: keyshare, pin, clinic_tool.py combinekeys (and pq*), then rotkey")


def cmd_keyshare(a):
    """mhe keyshare and signkey in a private folder (nothing read back from the server's folder), the key share
    signed, the ML-DSA key (--pq), the consortium description recorded; then the public files are published."""
    import shutil
    cons = _mcons(a)
    if os.path.exists(os.path.join(a.state, KA.PIN)):
        raise SystemExit(f"{a.state} has run keyshare already")
    os.makedirs(a.state, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("mhe_params.json", "consortium.json"):
            shutil.copy(os.path.join(a.dir, f), tmp)
        before = set(os.listdir(tmp))
        out = [mhe.run("keyshare", "-dir", tmp, "-state", a.state, "-party", a.party),
               mhe.run("signkey", "-dir", tmp, "-state", a.state, "-party", a.party)]
        with open(os.path.join(a.state, "party.txt"), "w") as f:
            f.write(str(a.party))
        out.append(KA.after_keyshare(tmp, a.state, cons))
        for f in sorted(set(os.listdir(tmp)) - before):
            shutil.copy(os.path.join(tmp, f), os.path.join(a.dir, f))
    print("\n".join(x.strip() for x in out if x and x.strip()))


def cmd_pin(a):
    cons = _mcons(a)
    CT.cmd_pin(a)
    if KA.pqsig(cons):
        print(KA.pin(a.dir, a.state, a.mldsa_fingerprints, a.trust_dir))


def cmd_pqkey(a):
    cons = _mcons(a)
    CT.cmd_pqkey(a)
    KA.attest(a.dir, a.state, cons, [f"mhe_pq_{CT._party(a)}.pub"])


def cmd_pqpair(a):
    cons = _mcons(a)
    KA.check(a.dir, a.state, cons, pq=True, cpk=False)
    CT.cmd_pqpair(a)
    own = CT._party(a)
    KA.attest(a.dir, a.state, cons, [f for j in range(cons["parties"]) if j != own        # pairgen writes one
                                     if os.path.exists(os.path.join(a.dir, f := f"mhe_pqpair_{own}_to_{j}.bin"))])


def cmd_pqopen(a):
    cons = _mcons(a)
    KA.check(a.dir, a.state, cons, pq=True, cpk=False, pairs=True)
    CT.cmd_pqopen(a)


def cmd_rotkey(a):
    cons = _mcons(a)
    print(mhe.run("gkgshare", "-dir", a.dir, "-state", a.state, "-party", CT._party(a),
                  "-block", cons["masked_solve"]["block"], "-colmix"))


def cmd_rotcombine(a):
    cons = _mcons(a)
    print(mhe.run("gkgcombine", "-dir", a.dir, "-block", cons["masked_solve"]["block"], "-colmix"))


# ---------------------------------------------------------------- clinic: encrypt

def _rounds_file(a):
    return os.path.join(a.state, "masked_rounds.txt")


def _last_round(a):
    p = _rounds_file(a)
    return max([int(x) for x in open(p).read().split()] or [0]) if os.path.exists(p) else 0


def cmd_encrypt(a):
    cons = _mcons(a)
    d, K, B, slots, _, _ = _layout(cons)
    os.makedirs(a.state, exist_ok=True)
    own = CT._party(a)
    if a.round <= _last_round(a):
        raise SystemExit(f"round {a.round} is not after this clinic's last round {_last_round(a)}: every round "
                         "number is used once (its pairwise masks would repeat)")
    _keys(a, cons)
    ledger = os.path.join(a.state, "submitted.txt")
    seen = set(open(ledger).read().split()) if os.path.exists(ledger) else set()
    if a.empty:
        F, y, new_h = np.zeros((0, d)), np.zeros(0, dtype=np.int64), []
    else:
        X, y = CT._load_features(a.features, cons)
        h = CT._row_hashes(X)
        keep = np.array([x not in seen for x in h], dtype=bool)
        first = {}
        for i, x in enumerate(h):
            if keep[i] and x in first:
                keep[i] = False
            first.setdefault(x, i)
        if (~keep).sum():
            print(f"  {int((~keep).sum())} images were submitted before and are skipped")
        F, y, new_h = feature_map(X[keep]), y[keep], [x for x, k in zip(h, keep) if k]
    G, C = client_stats(F, y, K)
    N = np.bincount(y, minlength=K).astype(float)
    ns = cons["masked_solve"]["n_scale"]
    cnt = np.zeros(slots)
    cnt[:K] = N
    v = np.concatenate([pack_cols(G / ns, B, slots), pack_cols(C / ns, B, slots), cnt])
    peers = ",".join(str(i) for i in range(cons["parties"]))
    rd = _rdir(a, a.round)
    os.makedirs(rd, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ct = os.path.join(tmp, "v.ct")
        mhe.write_vec(os.path.join(tmp, "v.f64"), v)
        mhe.run("encrypt", "-dir", a.dir, "-in", os.path.join(tmp, "v.f64"), "-out", ct)
        mhe.run_helper("pairmask", "-dir", a.dir, "-state", a.state, "-round", a.round, "-peers", peers,
                       "-in", ct, "-out", ct)
        if CT._pqon(cons):
            CT._pq_ready(a, cons)
            CT._pq("mask", "-dir", a.dir, "-state", a.state, "-round", a.round, "-peers", peers, "-in", ct,
                   "-out", ct)
        mhe.run("sign", "-state", a.state, "-in", ct, "-context", CT._sig_context(own, a.round),
                "-out", os.path.join(tmp, "v.sig"))
        blobs = [CT._read(ct), CT._read(os.path.join(tmp, "v.sig"))]
        mldsa = _mldsa_sign(a, cons, ct, CT._sig_context(own, a.round))
    meta = {"scheme": "threshold", "masked_solve": True, "party": own, "round": a.round, "n_floats": int(len(v)),
            "feature_dim": d, "n_classes": K, "dp": None, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if mldsa:
        meta["mldsa"] = mldsa[0].hex()
    out = os.path.join(rd, f"upd_{own}.npz")
    hf.save_update(out, blobs, meta)
    with open(_rounds_file(a), "a") as fh:
        fh.write(f"{a.round}\n")
    with open(os.path.join(a.state, f"masked_update_{a.round}.txt"), "w") as fh:
        fh.write(_sha(blobs[0]))
    np.savez(os.path.join(a.state, f"masked_own_{a.round}.npz"), G=G, C=C, N=N)
    with open(ledger, "a") as f:
        f.write("".join(x + "\n" for x in new_h))
    print(f"encrypted: {len(y)} images, round {a.round}, {os.path.getsize(out) / 1024 ** 2:.1f} MB -> {out}")


def _updates(a, r, cons):
    files = [os.path.join(_rdir(a, r), f"upd_{i}.npz") for i in range(cons["parties"])]
    return files if all(os.path.exists(f) for f in files) else None


def _verified_sum(a, r, cons, tmp, files):
    """Sum of the round's updates after clinic_tool's checks (signatures, all clinics, one round)."""
    for f in files:
        bl, meta = hf.load_update(f)
        if not meta.get("masked_solve"):
            raise SystemExit(f"{f}: not an update of the masked solve")
        if KA.pqsig(cons):
            ct = os.path.join(tmp, "mldsa_check.ct")
            with open(ct, "wb") as fh:
                fh.write(bl[0])
            _mldsa_verify(a, cons, meta["party"], ct, CT._sig_context(meta["party"], meta["round"]),
                          [bytes.fromhex(meta["mldsa"])] if meta.get("mldsa") else [], 0)
    a.updates = files
    sum_ct, _, digest, rnd, hashes = CT._mhe_sum(a, tmp, files, cons)
    if rnd != r:
        raise SystemExit(f"updates of round {rnd} in the folder of round {r}")
    return sum_ct, digest, hashes


def _parts(path, cons):
    _, _, _, _, nG, nC = _layout(cons)
    _, cts = read_cts(path)
    if len(cts) != nG + nC + 1:
        raise SystemExit(f"{path}: {len(cts)} ciphertexts, expected {nG + nC + 1}")
    return cts[:nG], cts[nG:nG + nC], cts[nG + nC:]


# ---------------------------------------------------------------- server

def _detenc_input(a, r, cons, name, tmp):
    """The ciphertext that every clinic encrypted deterministically (lam, z): identical and signed by all."""
    blobs, parties = set(), set()
    for i in range(cons["parties"]):
        f = os.path.join(_rdir(a, r), f"{name}_{i}.npz")
        if not os.path.exists(f):
            return None
        bl, meta = hf.load_update(f)
        if meta.get("step") != name or meta.get("round") != r or meta.get("party") != i:
            raise SystemExit(f"{f}: not the {name} of clinic {i} in round {r}")
        ct, sig = os.path.join(tmp, f"{name}{i}.ct"), os.path.join(tmp, f"{name}{i}.sig")
        for p, b in ((ct, bl[0]), (sig, bl[1])):
            with open(p, "wb") as fh:
                fh.write(b)
        try:
            mhe.run("verify", "-dir", a.dir, "-party", i, "-in", ct, "-context", f"masked-{name}|party={i}|round={r}",
                    "-sig", sig)
        except RuntimeError as e:
            raise SystemExit(f"{f}: {e}") from e
        _mldsa_verify(a, cons, i, ct, f"masked-{name}|party={i}|round={r}", bl, 2)
        blobs.add(bl[0])
        parties.add(i)
    if len(blobs) != 1:
        raise SystemExit(f"the clinics' encryptions of {name} differ: some clinic encrypted another value (or their "
                         "decryptions differ); the server stops and the round is abandoned")
    out = os.path.join(tmp, f"{name}.ct")
    with open(out, "wb") as fh:
        fh.write(blobs.pop())
    return out


def _publish(a, r, step, path, extra=None):
    blob = CT._read(path)
    hf.save_update(os.path.join(_rdir(a, r), f"{step}.npz"), [blob],
                   dict({"step": step, "round": r, "ct_sha256": _sha(blob)}, **(extra or {})))
    print(f"server: {step} of round {r} ({len(blob) / 1024 ** 2:.1f} MB)")


def _try_commit(a, cons, st, stf):
    """Add the open round to the cumulative sums once every clinic has signed that its own cumulative sums, with the
    round, are byte for byte the server's (a clinic signs only after it obtained the model of the round)."""
    r, ss = st.get("open"), a.server_state
    pending = os.path.join(ss, "cum_pending.ct")
    if not r or not os.path.exists(pending):
        return False
    for i in range(cons["parties"]):
        f = os.path.join(_rdir(a, r), f"done_{i}.npz")
        if not os.path.exists(f):
            return False
        bl, meta = hf.load_update(f)
        with tempfile.TemporaryDirectory() as tmp:
            sig = os.path.join(tmp, "s.sig")
            with open(sig, "wb") as fh:
                fh.write(bl[0])
            try:
                mhe.run("verify", "-dir", a.dir, "-party", i, "-in", pending,
                        "-context", f"masked-done|party={i}|round={r}", "-sig", sig)
            except RuntimeError as e:
                raise SystemExit(f"{f}: clinic {i}'s cumulative sums differ from the server's ({e})") from e
            _mldsa_verify(a, cons, i, pending, f"masked-done|party={i}|round={r}", bl, 1)
    os.replace(pending, os.path.join(ss, "cum.ct"))
    st.update(done=r, open=None)
    json.dump(st, open(stf, "w"))
    print(f"server: round {r} complete at every clinic, added to the cumulative sums")
    return True


def cmd_server(a):
    """One server step of round r, if its inputs are there: qc, then mv, then sz; commits a completed round."""
    cons = _mcons(a)
    d, K, B, slots, nG, nC = _layout(cons)
    r, rd, ss = a.round, _rdir(a, a.round), a.server_state
    os.makedirs(ss, exist_ok=True)
    stf = os.path.join(ss, "state.json")
    st = json.load(open(stf)) if os.path.exists(stf) else {"done": 0}
    a.state = None
    _try_commit(a, cons, st, stf)
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, blobs):
            p = os.path.join(tmp, name)
            write_cts(p, blobs, slots)
            return p

        def mat(name, P):
            p = os.path.join(tmp, name)
            mhe.write_vec(p, np.asarray(P).ravel())
            return p

        if not os.path.exists(os.path.join(rd, "qc.npz")):
            files = _updates(a, r, cons)
            if files is None:
                print("server: waiting for the updates of all clinics")
                return
            if r <= st["done"] or (st.get("open") and r <= st["open"]):
                raise SystemExit(f"round {r}: the server has completed round {st['done']}"
                                 + (f" and has round {st['open']} open" if st.get("open") else ""))
            if st.get("open"):                       # an abandoned round: its sums never enter the cumulative ones
                for f in ("cum_pending.ct", "masks.npz"):
                    if os.path.exists(os.path.join(ss, f)):
                        os.remove(os.path.join(ss, f))
                print(f"server: round {st['open']} abandoned, its sums and masks deleted")
            sum_ct, digest, _ = _verified_sum(a, r, cons, tmp, files)
            cum = os.path.join(ss, "cum.ct")
            pending = os.path.join(ss, "cum_pending.ct")
            if os.path.exists(cum):
                mhe.run("add", "-dir", a.dir, "-out", pending, cum, sum_ct)
            else:
                with open(pending, "wb") as fh:
                    fh.write(CT._read(sum_ct))
            Q, R, S = haar_orthogonal(d), haar_orthogonal(d), haar_orthogonal(d)
            np.savez(os.path.join(ss, "masks.npz"), R=R, S=S)
            _, Cp, _ = _parts(pending, cons)
            qc = os.path.join(tmp, "qc.ct")
            mhe.run("matmul", "-dir", a.dir, "-mat", mat("Q.f64", Q / np.abs(Q).max()), "-dim", d,
                    "-in", write("c.ct", Cp), "-out", qc, "-block", B, "-logscale", LS_MATMUL)
            st["open"] = r
            json.dump(st, open(stf, "w"))
            _publish(a, r, "qc", qc, {"sum_sha256": digest, "q_scale": float(np.abs(Q).max())})
            return
        if st["done"] >= r and not st.get("open"):
            print(f"server: round {r} is complete")
            return
        if st.get("open") != r:
            raise SystemExit(f"round {r} is not open at the server")
        pending = os.path.join(ss, "cum_pending.ct")
        if not os.path.exists(os.path.join(rd, "mv.npz")):
            lam = _detenc_input(a, r, cons, "lam", tmp)
            if lam is None:
                print("server: waiting for the shift (c/a) I of all clinics")
                return
            with np.load(os.path.join(ss, "masks.npz")) as m:
                R, S = m["R"], m["S"]
            Gp, Cp, _ = _parts(pending, cons)
            gl = os.path.join(tmp, "gl.ct")
            mhe.run("add", "-dir", a.dir, "-out", gl, write("g.ct", Gp), lam)
            m1, m2, v1 = (os.path.join(tmp, x) for x in ("m1.ct", "m2.ct", "v1.ct"))
            rr, rs = float(np.abs(R).max()), float(np.abs(S).max())
            mhe.run("matmul", "-dir", a.dir, "-mat", mat("R.f64", R / rr), "-dim", d, "-in", gl, "-out", m1,
                    "-block", B, "-logscale", LS_MATMUL)
            mhe.run("colmix", "-dir", a.dir, "-mat", mat("S.f64", S / rs), "-rows", d, "-cols", d, "-dim", d,
                    "-in", m1, "-out", m2, "-block", B, "-logscale", LS_COLMIX)
            mhe.run("matmul", "-dir", a.dir, "-mat", mat("R.f64", R / rr), "-dim", d, "-in", write("c.ct", Cp),
                    "-out", v1, "-block", B, "-logscale", LS_MATMUL)
            mv = write("mv.ct", read_cts(m2)[1] + read_cts(v1)[1])
            _publish(a, r, "mv", mv, {"lam_sha256": _sha(CT._read(lam))})
            return
        if not os.path.exists(os.path.join(rd, "sz.npz")):
            z = _detenc_input(a, r, cons, "z", tmp)
            if z is None:
                print("server: waiting for Z of all clinics")
                return
            with np.load(os.path.join(ss, "masks.npz")) as m:
                S = m["S"]
            sz = os.path.join(tmp, "sz.ct")
            mhe.run("matmul", "-dir", a.dir, "-mat", mat("S.f64", S / np.abs(S).max()), "-dim", d, "-in", z,
                    "-out", sz, "-block", B, "-logscale", LS_MATMUL)
            _publish(a, r, "sz", sz, {"z_sha256": _sha(CT._read(z))})
            os.remove(os.path.join(ss, "masks.npz"))
            return
    print(f"server: waiting for the clinics to complete round {r}")


# ---------------------------------------------------------------- clinic: advance

def _rec(a, r):
    p = os.path.join(a.state, f"masked_round_{r}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _save_rec(a, r, rec):
    with open(os.path.join(a.state, f"masked_round_{r}.json"), "w") as fh:
        json.dump(rec, fh)


def _share(a, cons, r, step, ct_path, sha):
    """Issue this clinic's decryption share of ct_path (sealed for every clinic); once per round and step."""
    mark = os.path.join(a.state, f"masked_share_{r}_{step}.txt")
    if os.path.exists(mark):
        if open(mark).read().strip() != sha:
            raise SystemExit(f"a share of a DIFFERENT {step} ciphertext of round {r} was already issued; no share")
        return
    _keys(a, cons, cpk=False)
    with open(mark, "w") as fh:
        fh.write(sha)
    with tempfile.TemporaryDirectory() as tmp:
        sh = os.path.join(tmp, "share.bin")
        if CT._pqon(cons):
            CT._pq_ready(a, cons)
            plain = os.path.join(tmp, "plain.bin")
            mhe.run("decshare", "-dir", a.dir, "-state", a.state, "-in", ct_path, "-out", plain)
            CT._pq("hseal", "-dir", a.dir, "-state", a.state, "-to", "all", "-in", plain, "-out", sh)
        else:
            mhe.run("decshare", "-dir", a.dir, "-state", a.state, "-in", ct_path, "-out", sh, "-seal")
        hf.save_update(os.path.join(_rdir(a, r), f"sh_{step}_{CT._party(a)}.npz"), [CT._read(sh)],
                       {"step": step, "round": r, "ct_sha256": sha, "party": CT._party(a), "pq": CT._pqon(cons)})
    print(f"clinic {CT._party(a)}: share of {step}, round {r}")


def _decrypt(a, cons, r, step, ct_path, sha):
    """Decrypt ct_path with the shares of all clinics, or None if some share is missing."""
    files = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(cons["parties"]):
            f = os.path.join(_rdir(a, r), f"sh_{step}_{i}.npz")
            if not os.path.exists(f):
                return None
            bl, sm = hf.load_update(f)
            if sm.get("ct_sha256") != sha or sm.get("step") != step or sm.get("party") != i:
                raise SystemExit(f"{f}: share of another ciphertext")
            if bool(sm.get("pq")) != CT._pqon(cons):
                raise SystemExit(f"{f}: share with another sealing than the consortium's")
            files.append(os.path.join(tmp, f"s{i}.bin"))
            with open(files[-1], "wb") as fh:
                fh.write(bl[0])
            if CT._pqon(cons):
                CT._pq("hopen", "-state", a.state, "-in", files[-1], "-out", files[-1] + ".open")
                files[-1] += ".open"
        out = os.path.join(tmp, "v.f64")
        mhe.run("combinedec", "-dir", a.dir, *([] if CT._pqon(cons) else ["-state", a.state]), "-in", ct_path,
                "-out", out, *files)
        return mhe.read_vec(out)


def _refuse(v, what, d=None, m=None, B=None):
    pad = 0.0
    if d is not None and d < B:
        pad = float(max(np.abs(v[j * B + d:(j + 1) * B]).max() for j in range(m)))
    if not np.all(np.isfinite(v)) or np.abs(v).max() > MAX_ABS * (1e3 if what == "counts" else 1) or pad > 1e-3:
        big = np.abs(v[np.isfinite(v)]).max() if np.isfinite(v).any() else np.inf
        raise SystemExit(f"the {what} do not decrypt to the masked solve (values up to {big:.1e}, padding {pad:.1e}): "
                         "some update is not a fresh masked encryption of the round (e.g. cancelled or replayed); "
                         "the round is abandoned")


def _server_ct(a, r, step, rec):
    """Path of the server's ciphertext of the step after the checks, or None if not there yet."""
    f = os.path.join(_rdir(a, r), f"{step}.npz")
    if not os.path.exists(f):
        return None
    bl, meta = hf.load_update(f)
    if meta.get("step") != step or meta.get("round") != r or _sha(bl[0]) != meta.get("ct_sha256"):
        raise SystemExit(f"{f}: not the {step} ciphertext of round {r}")
    need = {"qc": ("sum_sha256", rec.get("sum_sha256")), "mv": ("lam_sha256", rec.get("lam_sha256")),
            "sz": ("z_sha256", rec.get("z_sha256"))}[step]
    if meta.get(need[0]) != need[1]:
        raise SystemExit(f"{f}: the server's {step} is not computed from what this clinic checked ({need[0]})")
    p = os.path.join(a.state, f"_{step}_{r}.ct")
    with open(p, "wb") as fh:
        fh.write(bl[0])
    return p, meta


def _detenc_out(a, cons, r, name, X, rec):
    """Encrypt the d x m matrix X (already on GRID) with randomness from (consortium, round, name, X); sign; publish."""
    d, K, B, slots, _, _ = _layout(cons)
    _keys(a, cons)
    crs = json.load(open(os.path.join(a.dir, "mhe_params.json"), encoding="utf-8"))["crs"]
    seed = _sha(f"fclhe masked solve|{crs}|{r}|{name}|".encode() + np.ascontiguousarray(X, dtype="<f8").tobytes())
    own = CT._party(a)
    with tempfile.TemporaryDirectory() as tmp:
        mhe.write_vec(os.path.join(tmp, "x.f64"), pack_cols(X, B, slots))
        ct = os.path.join(tmp, "x.ct")
        _msolve("detenc", "-dir", a.dir, "-in", os.path.join(tmp, "x.f64"), "-seed", seed, "-out", ct)
        mhe.run("sign", "-state", a.state, "-in", ct, "-context", f"masked-{name}|party={own}|round={r}",
                "-out", os.path.join(tmp, "x.sig"))
        blobs = [CT._read(ct), CT._read(os.path.join(tmp, "x.sig"))]
        blobs += _mldsa_sign(a, cons, ct, f"masked-{name}|party={own}|round={r}")
    hf.save_update(os.path.join(_rdir(a, r), f"{name}_{own}.npz"), blobs, {"step": name, "round": r, "party": own})
    rec[f"{name}_sha256"] = _sha(blobs[0])
    print(f"clinic {own}: {name} of round {r} encrypted (deterministic)")


def _local_matmul(a, cons, r, P, tmp_name):
    """Enc(P C / n_scale) computed by this clinic from its own copy of the cumulative sums (deterministic)."""
    d, K, B, slots, _, _ = _layout(cons)
    _, Cp, _ = _parts(os.path.join(a.state, f"masked_cum_pending_{r}.ct"), cons)
    with tempfile.TemporaryDirectory() as tmp:
        write_cts(os.path.join(tmp, "c.ct"), Cp, slots)
        mhe.write_vec(os.path.join(tmp, "P.f64"), P.ravel())
        out = os.path.join(a.state, f"_{tmp_name}_{r}.ct")
        mhe.run("matmul", "-dir", a.dir, "-mat", os.path.join(tmp, "P.f64"), "-dim", d, "-in",
                os.path.join(tmp, "c.ct"), "-out", out, "-block", B, "-logscale", LS_MATMUL)
    return out, _sha(CT._read(out))


def cmd_advance(a):
    """One or more steps of this clinic in its current round (whatever its inputs allow); prints what it waits for."""
    cons = _mcons(a)
    d, K, B, slots, nG, nC = _layout(cons)
    ns = cons["masked_solve"]["n_scale"]
    r = _last_round(a)
    if r == 0:
        raise SystemExit("this clinic has not sent an update (encrypt)")
    rec = _rec(a, r)
    own = CT._party(a)
    while True:
        if rec.get("done"):
            print(f"clinic {own}: round {r} done")
            return
        if "sum_sha256" not in rec:                                    # check the round, own copy of the sums
            files = _updates(a, r, cons)
            if files is None:
                print(f"clinic {own}: waiting for the updates of all clinics")
                return
            with tempfile.TemporaryDirectory() as tmp:
                sum_ct, digest, hashes = _verified_sum(a, r, cons, tmp, files)
                if open(os.path.join(a.state, f"masked_update_{r}.txt")).read().strip() not in hashes:
                    raise SystemExit("this clinic's own update is not in the round; no share issued")
                cum = os.path.join(a.state, "masked_cum.ct")
                pend = os.path.join(a.state, f"masked_cum_pending_{r}.ct")
                if os.path.exists(cum):
                    mhe.run("add", "-dir", a.dir, "-out", pend, cum, sum_ct)
                else:
                    with open(pend, "wb") as fh:
                        fh.write(CT._read(sum_ct))
            _, _, cnt = _parts(pend, cons)
            p = os.path.join(a.state, f"_counts_{r}.ct")
            write_cts(p, cnt, slots)
            rec.update(sum_sha256=digest, counts_sha256=_sha(CT._read(p)))
            _save_rec(a, r, rec)
            _share(a, cons, r, "counts", p, rec["counts_sha256"])
            continue
        if "N" not in rec:
            v = _decrypt(a, cons, r, "counts", os.path.join(a.state, f"_counts_{r}.ct"), rec["counts_sha256"])
            if v is None:
                print(f"clinic {own}: waiting for the shares of the counts")
                return
            _refuse(v, "counts")
            N = np.round(v[:K])
            if np.abs(v[:K] - N).max() > 0.25 or np.abs(v[K:]).max() > 0.25:
                _refuse(np.array([np.inf]), "counts")
            pc = os.path.join(a.state, "masked_counts.json")      # total counts of this clinic's last completed round
            prev = np.array(json.load(open(pc))) if os.path.exists(pc) else np.zeros(K)
            mine = np.load(os.path.join(a.state, f"masked_own_{r}.npz"))["N"]
            others = N - prev - mine
            if (N < 0).any() or (others < 0).any():
                raise SystemExit(f"the class counts of round {r} are below the previous total plus this clinic's own "
                                 "(some clinic submitted negative counts); no further share, the round is abandoned")
            if mine.sum() > 0 and others.sum() < cons.get("min_others", 1):
                raise SystemExit(f"the other clinics add {int(others.sum())} images in round {r}, fewer than "
                                 f"{cons.get('min_others', 1)}: this clinic's update would be (nearly) isolated; no "
                                 "further share, the round is abandoned")
            if N.sum() > MAX_RATIO * ns:
                raise SystemExit(f"{int(N.sum())} images in all exceed {MAX_RATIO} x n_scale ({ns:g}): the masked "
                                 "matrices could overflow the modulus; a consortium with a larger --n-scale is needed")
            rec["N"] = N.tolist()
            _save_rec(a, r, rec)
            continue
        N = np.array(rec["N"])
        ok = N > 0.5
        n_tot, k_ok = float(N[ok].sum()), int(ok.sum())
        if "tau" not in rec:
            got = _server_ct(a, r, "qc", rec)
            if got is None:
                print(f"clinic {own}: waiting for the server (qc)")
                return
            p, meta = got
            _share(a, cons, r, "qc", p, meta["ct_sha256"])
            v = _decrypt(a, cons, r, "qc", p, meta["ct_sha256"])
            if v is None:
                print(f"clinic {own}: waiting for the shares of qc")
                return
            _refuse(v, "qc", d, K, B)
            QC = unpack_cols(v, d, K, B) * meta["q_scale"] * ns
            tau = (n_tot - math.fsum((QC[:, ok] ** 2 / N[ok][None, :]).ravel())) / max(1.0, n_tot - k_ok) / d
            aa, cc = (1 - SHRINK) / max(1.0, n_tot - k_ok), SHRINK * tau
            if not 0 < cc / aa / ns < 1.0:
                raise SystemExit("n_scale too small for this consortium (the shift exceeds 1), or no images")
            q, s = _quant(np.eye(d) * (cc / aa) / ns)         # (c/a) I / n_scale, rounded relative to its size
            lam = q * s
            rec.update(tau=float(tau), lam=float(lam[0, 0]))
            _detenc_out(a, cons, r, "lam", lam, rec)
            _save_rec(a, r, rec)
            continue
        if "zeta" not in rec:
            got = _server_ct(a, r, "mv", rec)
            if got is None:
                print(f"clinic {own}: waiting for the server (mv)")
                return
            p, meta = got
            _share(a, cons, r, "mv", p, meta["ct_sha256"])
            v = _decrypt(a, cons, r, "mv", p, meta["ct_sha256"])
            if v is None:
                print(f"clinic {own}: waiting for the shares of mv")
                return
            _refuse(v[:nG * slots], "masked matrix", d, d, B)
            _refuse(v[nG * slots:], "masked right-hand side", d, K, B)
            M, V = unpack_cols(v[:nG * slots], d, d, B), unpack_cols(v[nG * slots:], d, K, B)
            try:
                check_masked_matrix(M)
            except ValueError as e:
                raise SystemExit(f"masked matrix refused: {e}; the round is abandoned") from e
            Zq, zeta = _quant(_dsolve(M, V))
            rec["zeta"] = zeta
            _detenc_out(a, cons, r, "z", Zq, rec)
            _save_rec(a, r, rec)
            continue
        if "W1" not in rec:
            got = _server_ct(a, r, "sz", rec)
            if got is None:
                print(f"clinic {own}: waiting for the server (sz)")
                return
            p, meta = got
            _share(a, cons, r, "sz", p, meta["ct_sha256"])
            v = _decrypt(a, cons, r, "sz", p, meta["ct_sha256"])
            if v is None:
                print(f"clinic {own}: waiting for the shares of sz")
                return
            _refuse(v, "solution", d, K, B)
            # Z = rho_s S^T (G + (c/a) I)^-1 C up to n_scale, so S Z / rho_s = (G + (c/a) I)^-1 C / zeta
            Ginv_C = unpack_cols(v, d, K, B) * rec["zeta"]
            aa = (1 - SHRINK) / max(1.0, n_tot - k_ok)
            W1 = Ginv_C / aa / np.where(ok, N, 1.0)[None, :]
            W1[:, ~ok] = 0.0
            P1 = np.zeros((d, d))
            P1[:K] = W1.T
            P1q, s1 = _quant(P1)
            rec.update(W1=(P1q[:K].T * s1).tolist(), s1=s1)
            p, sha = _local_matmul(a, cons, r, P1q, "x1")
            rec["x1_sha256"] = sha
            _save_rec(a, r, rec)
            _share(a, cons, r, "x1", p, sha)
            continue
        if "W" not in rec:
            v = _decrypt(a, cons, r, "x1", os.path.join(a.state, f"_x1_{r}.ct"), rec["x1_sha256"])
            if v is None:
                print(f"clinic {own}: waiting for the shares of x1")
                return
            _refuse(v, "product", d, K, B)
            W1 = np.array(rec["W1"])
            X = unpack_cols(v, d, K, B)[:K] * rec["s1"] * ns
            aa = (1 - SHRINK) / max(1.0, n_tot - k_ok)
            Kmat = (X / np.where(ok, N, 1.0)[None, :]).T
            H = np.eye(K) - aa * np.where(ok, N, 0.0)[:, None] * Kmat
            W = _dsolve(H.T, W1.T).T                            # W1 H^-1
            P2 = np.zeros((d, d))
            P2[:K] = W.T
            P2q, s2 = _quant(P2)
            rec.update(W=(P2q[:K].T * s2).tolist(), s2=s2)
            p, sha = _local_matmul(a, cons, r, P2q, "x2")
            rec["x2_sha256"] = sha
            _save_rec(a, r, rec)
            _share(a, cons, r, "x2", p, sha)
            continue
        v = _decrypt(a, cons, r, "x2", os.path.join(a.state, f"_x2_{r}.ct"), rec["x2_sha256"])
        if v is None:
            print(f"clinic {own}: waiting for the shares of x2")
            return
        _refuse(v, "product", d, K, B)
        W = np.array(rec["W"])
        X2 = unpack_cols(v, d, K, B)[:K] * rec["s2"] * ns
        b = -0.5 * np.diag(X2) / np.where(ok, N, 1.0)
        b[~ok] = -np.inf
        Go, Co, No = _own_cum(a, K)
        own_r = np.load(os.path.join(a.state, f"masked_own_{r}.npz"))
        Go, Co, No = Go + own_r["G"], Co + own_r["C"], No + own_r["N"]
        src, info = "joint", {}
        if getattr(a, "holdout", None) and No.sum() > 0:
            Wl, bl_ = lda_weights(Go, Co, No, shrink=SHRINK)
            Xh, yh = CT._load_features(a.holdout, cons)
            Fh = feature_map(Xh)
            acc_j = float((np.argmax(Fh @ W + b, 1) == yh).mean())
            acc_l = float((np.argmax(Fh @ Wl + bl_, 1) == yh).mean())
            info = {"holdout_acc_joint": acc_j, "holdout_acc_local": acc_l, "tolerance": a.tolerance}
            if acc_j < acc_l - a.tolerance:
                src = "local"
                print(f"clinic {own}: the joint model of round {r} is worse on this clinic's hold-out images than its "
                      f"own ({acc_j:.4f} < {acc_l:.4f} - {a.tolerance}): the clinic keeps its own model (poisoning?)")
        Wu, bu = (W, b) if src == "joint" else (Wl, bl_)
        np.savez_compressed(os.path.join(a.state, "masked_model.npz"), W=Wu, b=bu, round=r, source=src,
                            W_joint=W, b_joint=b, **{k: np.array(v) for k, v in info.items()})
        np.savez(os.path.join(a.state, "masked_own_cum.npz"), G=Go, C=Co, N=No)
        with open(os.path.join(a.state, "masked_counts.json"), "w") as fh:
            json.dump(N.tolist(), fh)
        cum = os.path.join(a.state, "masked_cum.ct")
        os.replace(os.path.join(a.state, f"masked_cum_pending_{r}.ct"), cum)
        with tempfile.TemporaryDirectory() as tmp:      # receipt: the server adds the round only with all of them
            mhe.run("sign", "-state", a.state, "-in", cum, "-context", f"masked-done|party={own}|round={r}",
                    "-out", os.path.join(tmp, "d.sig"))
            hf.save_update(os.path.join(_rdir(a, r), f"done_{own}.npz"),
                           [CT._read(os.path.join(tmp, "d.sig"))]
                           + _mldsa_sign(a, cons, cum, f"masked-done|party={own}|round={r}"),
                           {"step": "done", "round": r, "party": own})
        for f in os.listdir(a.state):
            if f.startswith("_") and f.endswith(f"_{r}.ct"):
                os.remove(os.path.join(a.state, f))
        rec["done"] = True
        _save_rec(a, r, rec)
        print(f"clinic {own}: model of round {r}, LDA of all data so far ({k_ok} classes, {int(n_tot)} images)")


def _own_cum(a, K):
    """This clinic's own statistics of all completed rounds (plaintext, private)."""
    p = os.path.join(a.state, "masked_own_cum.npz")
    if not os.path.exists(p):
        return 0.0, 0.0, np.zeros(K)
    with np.load(p) as m:
        return m["G"], m["C"], m["N"]


# ---------------------------------------------------------------- use of the model

def _model(a):
    p = os.path.join(a.state, "masked_model.npz")
    if not os.path.exists(p):
        raise SystemExit("no model yet: complete a round (advance)")
    with np.load(p) as m:
        return m["W"], m["b"]


def cmd_evaluate(a):
    cons = _mcons(a)
    X, y = CT._load_features(a.features, cons)
    W, b = _model(a)
    pred = np.argmax(feature_map(X) @ W + b, axis=1)
    acc = float((pred == y).mean())
    print(f"accuracy: {acc:.4f} on {len(y)} images ({int(np.isfinite(b).sum())} classes in the model)")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"accuracy": acc, "n": int(len(y)), "pred": pred.tolist()}, f)
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, state=False):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True, help="consortium directory (shared public files)")
        if state:
            p.add_argument("--state", required=True, help="private directory of the clinic")
        return p

    p = add("init")
    p.add_argument("--classes", nargs="+", required=True)
    p.add_argument("--parties", type=int, required=True)
    p.add_argument("--dim", type=int, default=FEATURE_DIM)
    p.add_argument("--channels", type=int, choices=[1, 3], default=3)
    p.add_argument("--downscale28", action="store_true")
    p.add_argument("--n-scale", type=float, default=1e3,
                   help="public scaling of the sums: rounds are refused once the total number of images exceeds "
                        f"{MAX_RATIO} x n_scale (headroom of the modulus); a larger value costs precision")
    p.add_argument("--pq", action="store_true",
                   help="hybrid X25519 + ML-KEM-768 layer (as clinic_tool.py --pq) and hybrid Ed25519 + ML-DSA-65 "
                        "signatures")
    p.add_argument("--min-others", type=int, default=1,
                   help="a contributing clinic refuses a round in which the others add fewer images")
    p = add("keyshare", state=True)
    p.add_argument("--party", type=int, required=True)
    p = add("pin", state=True)
    p.add_argument("--fingerprints", nargs="+", default=None)
    p.add_argument("--mldsa-fingerprints", nargs="+", default=None)
    p.add_argument("--trust-dir", action="store_true", help="accept the shared folder as it is (simulation only)")
    add("pqkey", state=True)
    add("pqpair", state=True)
    add("pqopen", state=True)
    add("rotkey", state=True)
    add("rotcombine")
    p = add("encrypt", state=True)
    p.add_argument("--round", type=int, required=True, help="round number announced by the coordinator")
    p.add_argument("--features")
    p.add_argument("--empty", action="store_true")
    p = add("server")
    p.add_argument("--server-state", required=True, help="private directory of the server")
    p.add_argument("--round", type=int, required=True)
    p = add("advance", state=True)
    p.add_argument("--holdout", default=None, help="labelled features of this clinic for the acceptance check")
    p.add_argument("--tolerance", type=float, default=0.02)
    p = add("evaluate", state=True)
    p.add_argument("--features", required=True)
    p.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "encrypt" and not a.empty and not a.features:
        ap.error("encrypt: --features or --empty is required")
    {"init": cmd_init, "keyshare": cmd_keyshare, "pin": cmd_pin, "pqkey": cmd_pqkey, "pqpair": cmd_pqpair,
     "pqopen": cmd_pqopen, "rotkey": cmd_rotkey, "rotcombine": cmd_rotcombine, "encrypt": cmd_encrypt,
     "server": cmd_server, "advance": cmd_advance, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
