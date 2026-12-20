#!/usr/bin/env python3
"""Method 2 as a tool: clinics and the server are separate processes that exchange files.

Works with any image collection organised as one sub-folder per class.

Coordinator (once)
    init         consortium description: class list and parameters (public file)
    keygen       keys: secret.ctx (clinics only) and public.ctx (server)
Clinic
    features     images -> frozen ViT-Tiny features (needs torch, timm)
    encrypt      features -> statistics -> optional DP noise -> ciphertext file
    apply        decrypt the aggregate and update the local model
    evaluate     accuracy on labelled features
    predict      diagnosis for one image
Server (no secret key)
    aggregate    add the clinics' ciphertexts

Example, three clinics, one task:

    python apps/clinic_tool.py init     --dir cons --classes ADI BACK DEB LYM MUC MUS NORM STR TUM
    python apps/clinic_tool.py keygen   --dir cons
    python apps/clinic_tool.py features --dir cons --images path/to/clinicA --out A.npz
    python apps/clinic_tool.py encrypt  --dir cons --state stateA --features A.npz --out updA.npz
    ... the same for clinics B and C ...
    python apps/clinic_tool.py aggregate --dir cons --updates updA.npz updB.npz updC.npz --out sum.npz
    python apps/clinic_tool.py apply    --dir cons --state stateA --sum sum.npz
    python apps/clinic_tool.py predict  --dir cons --state stateA --image scan.png

Threshold mode (--scheme threshold, needs `python scripts/build_mhe.py`): every clinic
holds a key share and nobody holds the full secret key.

    python apps/clinic_tool.py init        --dir cons --classes ... --scheme threshold --parties 3
    python apps/clinic_tool.py keyshare    --dir cons --state stateA --party 0      # every clinic
    python apps/clinic_tool.py pin         --dir cons --state stateA --fingerprints f0 f1 f2   # every clinic
    python apps/clinic_tool.py combinekeys --dir cons
    python apps/clinic_tool.py encrypt     --dir cons --state stateA --features A.npz --out updA.npz
    python apps/clinic_tool.py decshare    --dir cons --state stateA --updates updA.npz updB.npz updC.npz --out shA.npz
    python apps/clinic_tool.py apply       --dir cons --state stateA --updates updA.npz updB.npz updC.npz \\
                                           --shares shA.npz shB.npz shC.npz

keyshare prints the fingerprint of the clinic's signing key; the clinics exchange the fingerprints outside the
server's channel (at registration), and pin stores the verification keys in each clinic's state only if they match,
so a server that substitutes keys in the shared folder is detected.

Key authentication (apps/key_auth.py, always on in threshold mode). The collective public key (mhe_cpk.bin) and the
consortium description lie in the folder the server controls. keyshare therefore runs in a private folder, signs the
clinic's public key share and records the description and the own share in the clinic's state; before a clinic uses
key material (tshare, tcombine, pqpair, pqopen, encrypt, decshare, apply) it checks that the description has not
changed, that every clinic's box key and key share carry the signature of its pinned key, and that mhe_cpk.bin is the
combination of the verified shares; every verified file is recorded by hash and may not change afterwards. A server
that puts the public key of its own secret in the folder, or switches the masks off in consortium.json, is refused
before anything is encrypted. A state made by an older version has no record and is refused; every clinic then runs
python apps/key_auth.py after-keyshare --dir cons --state stateA  once (and the checks start from that moment).
In single-key mode a clinic encrypts under its own context (secret.ctx), never under public.ctx, which only the
server uses.
Each clinic adds all updates itself and issues a decryption share only for that
sum, after checking signatures, the set of clinics and the round number. With
--threshold-t t any t clinics can decrypt: after combinekeys every clinic runs
tshare, then tcombine, and a round needs updates and shares of t clinics. A sum has exactly one
decrypting set: the t lowest-indexed clinics whose updates are in it (decshare computes it;
--active, if given, must equal it). A clinic in two sets of one sum would learn the sum in the
first and commit to a forged share in the second, so reveal and apply refuse any other set; if a
clinic of the set does not release its share, the round fails and the next one is sent with
--peers excluding it.

Decryption shares are sealed for every clinic (X25519 + AES-GCM), so they can travel
through the server, which cannot combine them. The server only sees ciphertexts. After
decryption a clinic knows the sum of the others' statistics; only DP noise (--dp-eps)
limits what it can infer from it.

Share commitments (threshold consortia made by init of this version: share_commit in consortium.json). Decryption
shares are not computed in the open: a clinic that released its share last could open the others' shares (they are
sealed for every clinic, itself included), decrypt the sum, and release its share plus an encoding of T - sum, so
that every clinic decrypts T, statistics of its choice (mhe/forge). Therefore

    decshare  keeps the plain share in the clinic's private state and writes only a commitment: the SHA-256 of the
              share, bound to clinic, round, sum and decrypting set, signed with Ed25519 (and ML-DSA with --pq);
    reveal --updates ... --commits <the commitments of the whole decrypting set> --out share.npz
              releases the sealed share only when every clinic of the set has a valid commitment for the same sum;
    apply ... --commits <the same>  opens every share and refuses the round, naming the clinic, if a share does
              not hash to its author's commitment.

A clinic thus fixes its share before it can see another one, and each released share carries a signed receipt of
the commitments its clinic verified, so a commitment re-signed after the others revealed is refused and named.
Not covered: a share forged before the sum is known (the same as a forged update), and a clinic that sees the
others' shares and then withholds its own (the round fails).

Pairwise masks (default in threshold mode; --no-pairmask at init turns them off). Signatures
do not stop a deviating clinic from submitting own - (other clinics' ciphertexts): RLWE
ciphertexts are malleable, the forged update is valid and signed by its sender, every check
above passes, and the honest decryption then hands it the statistics of the one clinic it did
not cancel (mhe/cancel). So before signing, every clinic adds to its ciphertext a uniform
polynomial of R_Q for each other clinic of the round, derived from the X25519 secret of the
pair (pinned keys), the round and the pair, with opposite signs at the two ends
(mhe/pairmask). In the honest sum of a round all masks cancel exactly; any other combination
of ciphertexts - a cancelled one, a single clinic's ciphertext decrypted by a coalition of t
clinics, a ciphertext of an earlier round - decrypts to noise, which apply detects and
refuses. With --threshold-t the clinics that submit in a round must be listed at encrypt
(--peers); the sum must contain exactly them.

Checks against a participant (threshold consortia made by init of this version; consortium.json carries
participant_checks and min_others, and key authentication stops the server from removing them). Every update
declares its number of images (n_images), bound into its Ed25519 and ML-DSA signatures. A decrypted sum minus a
clinic's own update is the sum of the others: if, for a clinic v with images and another clinic j, the clinics other
than v and j hold fewer than --min-others images (default 1), j would get v's statistics (nearly) alone. Then

    announce  every clinic signs its number of new images for the round (ann_p_r{r}.json), and
    encrypt --announcements <all of them>  refuses the round before anything is encrypted or recorded (postponed:
              announce again when more clinics have new images);
    decshare  refuses such a sum in any case (also without announcements; such a round cannot be repeated);
    apply     compares trace(G) of the decrypted sum (= its number of images, unit-norm features) with the declared
              total, and checks that C is consistent with G and that total (sum of column norms and
              trace(C^T G^-1 C) at most the total, core/sumcheck.py); a clinic that declared images it did not send,
              or inflated its C, is found here, after decryption: nothing is applied and the clinic blocks itself
              (blocked.json) - the consortium has to be set up again;
    apply --holdout F.npz [--tolerance 0.02]  keeps the joint model of the round only if it is not worse on the
              clinic's own labelled hold-out images than the model of its own data; otherwise only the clinic's own
              statistics of the round are added (a poisoned round is not taken over).

With two clinics every round would be refused: init then needs --min-others 0 (and warns). Not covered: a clinic that
sends made-up statistics consistent with its declared count (with N-1 such clinics a victim's statistics are
isolated: the limit of any aggregation of sums), poisoning below the tolerance, Sybil clinics. The number of new
images of each clinic per round is visible to the server and the clinics.

    python apps/clinic_tool.py announce --dir cons --state stateA --features A.npz --out cons/ann_0_r1.json
    python apps/clinic_tool.py encrypt  --dir cons --state stateA --features A.npz --out updA.npz \\
                                        --announcements cons/ann_*_r1.json

Post-quantum layer (--pq at init, needs `python scripts/build_pq.py`). The Shamir shares of the
secret key (t < N), the decryption shares and the mask seeds above are protected by X25519 only:
whoever records the server's folder now and breaks X25519 later ('harvest now, decrypt later')
opens them. With --pq every clinic also holds an ML-KEM-768 key (signed under its pinned key) and an ML-DSA-65 key
(hybrid signatures, needs `python scripts/build_helpers.py`), whose fingerprint keyshare prints next to the Ed25519
one and pin checks (--mldsa-fingerprints): key shares, box keys, ML-KEM keys and pair files and every update are
accepted only if both the Ed25519 and the ML-DSA signature verify, so the binding of keys to clinics also holds
against an attacker who can forge Ed25519 while the protocol runs:

    python apps/clinic_tool.py pqkey  --dir cons --state stateA      # every clinic, after pin
    python apps/clinic_tool.py pqpair --dir cons --state stateA      # every clinic, after all pqkey
    python apps/clinic_tool.py pqopen --dir cons --state stateA      # every clinic, after all pqpair

and then Shamir shares and decryption shares are sealed under a key derived from both an X25519
and an ML-KEM shared secret, and a second layer of pairwise masks comes from ML-KEM pair secrets
(mhe/pq). Shamir shares are generated in a private temporary folder, so no share under X25519
alone is ever written to the shared folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import SENSITIVITY, client_stats, feature_map, pack, packed_size, solve, unpack  # noqa: E402
from core.dp_accountant import epsilon, noise_for_epsilon  # noqa: E402
from core.profile import BACKBONE, FEATURE_DIM  # noqa: E402
from core.sumcheck import check_sum  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import key_auth as KA  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _cons(a):
    p = os.path.join(a.dir, "consortium.json")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found: run  clinic_tool.py init --dir {a.dir} --classes ...")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _row_hashes(F):
    return [hashlib.sha256(np.ascontiguousarray(r, dtype=np.float32).tobytes()).hexdigest()
            for r in F]


def _threshold(cons):
    return cons.get("scheme") == "threshold"


def _pqon(cons):
    return bool(cons.get("pq"))


def _pq(*args):
    if not mhe.helper("pq"):
        raise SystemExit("the consortium uses the post-quantum layer: build it with  python scripts/build_pq.py")
    return mhe.run_helper("pq", *args)


def _t(cons):
    return cons.get("threshold_t") or cons["parties"]


def cmd_init(a):
    if len(set(a.classes)) != len(a.classes) or len(a.classes) < 2:
        raise SystemExit("at least two distinct class names are required")
    os.makedirs(a.dir, exist_ok=True)
    if a.scheme == "threshold":
        if a.parties < 2:
            raise SystemExit("threshold mode: --parties (at least 2) is required")
        t = a.threshold_t or a.parties
        if not 2 <= t <= a.parties:
            raise SystemExit("--threshold-t must be between 2 and the number of clinics")
        if a.pq and a.no_pairmask:
            raise SystemExit("--pq needs the pairwise masks")
        if a.pq and not mhe.helper("pq"):
            raise SystemExit("--pq: build the post-quantum layer first (python scripts/build_pq.py)")
        if a.pq and not mhe.helper("sig"):
            raise SystemExit("--pq: build the ML-DSA helper first (python scripts/build_helpers.py)")
        if a.min_others < 0:
            raise SystemExit("--min-others must be >= 0")
        if a.parties == 2 and a.min_others > 0:
            raise SystemExit("with 2 clinics the decrypted sum minus a clinic's own update is the other clinic's "
                             "statistics, so every round would be refused; accept that explicitly with --min-others 0")
        if a.min_others == 0:
            print("WARNING: --min-others 0: a round in which only one other clinic has images gives each of the two "
                  "the other's statistics exactly")
        elif t == 2:
            print("note: a round needs at least 3 clinics with images (with 2 each learns the other's statistics)")
        print("  " + mhe.run("setup", "-dir", a.dir, "-parties", a.parties, "-threshold", t))
    elif a.pq:
        raise SystemExit("--pq is for --scheme threshold")
    cons = {"classes": a.classes, "feature_dim": a.dim, "lam": a.lam, "scheme": a.scheme,
            "parties": a.parties if a.scheme == "threshold" else None,
            "threshold_t": (a.threshold_t or a.parties) if a.scheme == "threshold" else None,
            "pairmask": a.scheme == "threshold" and not a.no_pairmask,
            "pq": a.scheme == "threshold" and bool(a.pq),
            "pqsig": a.scheme == "threshold" and bool(a.pq),
            "participant_checks": a.scheme == "threshold",
            "share_commit": a.scheme == "threshold",
            "min_others": a.min_others if a.scheme == "threshold" else None,
            "backbone": f"{BACKBONE} (timm, frozen)", "channels": a.channels,
            "downscale_to_28": bool(a.downscale28),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.dir, "consortium.json"), "w", encoding="utf-8") as f:
        json.dump(cons, f, indent=2, ensure_ascii=False)
    print(f"consortium: {len(a.classes)} classes, {a.dim}-d features, "
          f"{packed_size(a.dim, len(a.classes))} statistics -> {a.dir}/consortium.json")


def cmd_keygen(a):
    if _threshold(_cons(a)):
        raise SystemExit("threshold mode has no shared key: every clinic runs keyshare, then combinekeys")
    sec, pub = hf.make_contexts()
    for name, blob in (("secret.ctx", sec), ("public.ctx", pub)):
        with open(os.path.join(a.dir, name), "wb") as f:
            f.write(blob)
    print(f"keys: {a.dir}/secret.ctx for the clinics only, {a.dir}/public.ctx for the server")


def cmd_keyshare(a):
    if not _threshold(_cons(a)):
        raise SystemExit("keyshare is for --scheme threshold; use keygen otherwise")
    print(mhe.run("keyshare", "-dir", a.dir, "-state", a.state, "-party", a.party))
    print(mhe.run("signkey", "-dir", a.dir, "-state", a.state, "-party", a.party))
    with open(os.path.join(a.state, "party.txt"), "w") as f:
        f.write(str(a.party))


def cmd_pin(a):
    """Pin the verification keys of all clinics in this clinic's state, checked against fingerprints that the
    clinics exchanged outside the server's channel (keyshare prints each clinic's own)."""
    if not _threshold(_cons(a)):
        raise SystemExit("pin is for --scheme threshold")
    if a.fingerprints:
        print(mhe.run("pin", "-dir", a.dir, "-state", a.state, "-fingerprints", ",".join(a.fingerprints)))
    elif a.trust_dir:
        print(mhe.run("pin", "-dir", a.dir, "-state", a.state, "-trust-dir"))
    else:
        raise SystemExit("pin needs --fingerprints of all clinics (obtained outside the server's channel); "
                         "--trust-dir only for a simulation on one machine")


def cmd_combinekeys(a):
    if not _threshold(_cons(a)):
        raise SystemExit("combinekeys is for --scheme threshold")
    print(mhe.run("combinekeys", "-dir", a.dir))


def _pq_ready(a, cons):
    n, own = cons["parties"], _party(a)
    missing = [q for q in range(n) if q != own and not os.path.exists(os.path.join(a.state, f"mhe_pqpair_{q}.key"))]
    if not os.path.exists(os.path.join(a.state, "mhe_pq.key")) or missing:
        raise SystemExit("post-quantum layer not set up: run pqkey, pqpair and pqopen at every clinic first"
                         + (f" (no pair secret with clinics {missing})" if missing else ""))


def cmd_tshare(a):
    cons = _cons(a)
    if not _threshold(cons) or _t(cons) >= cons["parties"]:
        raise SystemExit("tshare is needed only when --threshold-t is below the number of clinics")
    if not _pqon(cons):
        print(mhe.run("tsharegen", "-dir", a.dir, "-state", a.state))
        return
    _pq_ready(a, cons)
    own = _party(a)
    with tempfile.TemporaryDirectory() as tmp:
        # the X25519-sealed shares are written to a private folder and only their hybrid sealing is published
        for f in os.listdir(a.dir):
            if f == "mhe_params.json" or f.startswith("mhe_box_"):
                shutil.copy(os.path.join(a.dir, f), tmp)
        print(mhe.run("tsharegen", "-dir", tmp, "-state", a.state))
        for j in range(cons["parties"]):
            name = f"mhe_tshare_{own}_to_{j}.bin"
            _pq("hseal", "-dir", a.dir, "-state", a.state, "-to", j, "-in", os.path.join(tmp, name),
                "-out", os.path.join(a.dir, name + ".pq"))
    print(f"clinic {own}: Shamir shares sealed under X25519 + ML-KEM-768")


def cmd_tcombine(a):
    cons = _cons(a)
    if not _threshold(cons) or _t(cons) >= cons["parties"]:
        raise SystemExit("tcombine is needed only when --threshold-t is below the number of clinics")
    if not _pqon(cons):
        print(mhe.run("tsharecombine", "-dir", a.dir, "-state", a.state))
        return
    _pq_ready(a, cons)
    own = _party(a)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(a.dir, "mhe_params.json"), tmp)
        for i in range(cons["parties"]):
            name = f"mhe_tshare_{i}_to_{own}.bin"
            src = os.path.join(a.dir, name + ".pq")
            if not os.path.exists(src):
                raise SystemExit(f"missing Shamir share from clinic {i}: run tshare at every clinic first")
            _pq("hopen", "-state", a.state, "-in", src, "-out", os.path.join(tmp, name))
        print(mhe.run("tsharecombine", "-dir", tmp, "-state", a.state))


def _pq_cmd(a, step):
    cons = _cons(a)
    if not _threshold(cons) or not _pqon(cons):
        raise SystemExit("pqkey / pqpair / pqopen are for a consortium created with --pq")
    if step == "keygen" and not os.path.exists(os.path.join(a.state, "mhe_pins.json")):
        raise SystemExit("pin the clinics' verification keys first (pin)")
    out = _pq(step, "-dir", a.dir, "-state", a.state)
    print(out)


def cmd_pqkey(a):
    _pq_cmd(a, "keygen")


def cmd_pqpair(a):
    _pq_cmd(a, "pairgen")


def cmd_pqopen(a):
    _pq_cmd(a, "pairopen")


# ---------------------------------------------------------------- key authentication (wrappers; the functions above
# are also used by apps/clinic_masked.py, which runs the same checks itself, and keep their behaviour)
def _auth(a, cons, cpk=True, pq=None, pairs=False):
    """Verify the consortium's key material before this clinic uses it (apps/key_auth.py check)."""
    if not KA.check(a.dir, a.state, cons, pq=_pqon(cons) if pq is None else pq, cpk=cpk, pairs=pairs):
        raise SystemExit(f"{a.state} holds no key-authentication record, so the collective key and the consortium "
                         "description cannot be checked; this clinic stops. A consortium set up with an older version: "
                         f"every clinic runs  python apps/key_auth.py after-keyshare --dir {a.dir} --state <its "
                         "state>  once")


def cmd_keyshare_auth(a):
    """keyshare and signkey in a private folder (nothing read back from the server's folder), the key share signed,
    the ML-DSA key (--pq), the consortium description recorded; then the new public files are published."""
    cons = _cons(a)
    if not _threshold(cons):
        raise SystemExit("keyshare is for --scheme threshold; use keygen otherwise")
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


def cmd_pin_auth(a):
    cons = _cons(a)
    cmd_pin(a)
    if KA.pqsig(cons):
        print(KA.pin(a.dir, a.state, a.mldsa_fingerprints, a.trust_dir))


def cmd_pqkey_auth(a):
    cons = _cons(a)
    cmd_pqkey(a)
    KA.attest(a.dir, a.state, cons, [f"mhe_pq_{_party(a)}.pub"])


def cmd_pqpair_auth(a):
    cons = _cons(a)
    _auth(a, cons, cpk=False, pq=True)
    cmd_pqpair(a)
    own = _party(a)
    KA.attest(a.dir, a.state, cons, [f for j in range(cons["parties"]) if j != own       # pairgen writes one end
                                     if os.path.exists(os.path.join(a.dir, f := f"mhe_pqpair_{own}_to_{j}.bin"))])


def cmd_pqopen_auth(a):
    cons = _cons(a)
    _auth(a, cons, cpk=False, pq=True, pairs=True)
    cmd_pqopen(a)


def cmd_tshare_auth(a):
    cons = _cons(a)
    if _threshold(cons):
        _auth(a, cons)
    cmd_tshare(a)


def cmd_tcombine_auth(a):
    cons = _cons(a)
    if _threshold(cons):
        _auth(a, cons)
    cmd_tcombine(a)


def _sum_auth(a, tmp, update_files, cons):
    """_mhe_sum, and with hybrid signatures every update's ML-DSA signature as well (a clinic against its pinned
    keys, the server against the folder's)."""
    res = _mhe_sum(a, tmp, update_files, cons)
    if KA.pqsig(cons):
        state = getattr(a, "state", None)
        for i, (f, m) in enumerate(zip(update_files, res[1])):
            if not m.get("mldsa"):
                raise SystemExit(f"{f}: no ML-DSA signature (the consortium uses hybrid signatures)")
            try:
                KA.verify_blob(a.dir, state, m["party"], os.path.join(tmp, f"u{i}.ct"),
                               "mldsa|" + _upd_context(cons, m), bytes.fromhex(m["mldsa"]))
            except (RuntimeError, ValueError) as e:
                raise SystemExit(f"{f}: invalid ML-DSA signature of clinic {m['party']} ({str(e).strip()})") from e
    return res


def _party(a):
    p = os.path.join(a.state, "party.txt")
    if not os.path.exists(p):
        raise SystemExit(f"no clinic index in {a.state}: run keyshare first")
    return int(open(p).read().strip())


def _mask_peers(a, cons, own):
    n, t = cons["parties"], _t(cons)
    if t < n and not a.peers:
        print(f"note: {t}-of-{n} scheme, no --peers: the update is masked for all {n} clinics and the round needs "
              "all of them; if some are offline, encrypt again with --peers <the clinics that submit>")
    peers = sorted(set(a.peers)) if a.peers else list(range(n))
    if own not in peers or not set(peers) <= set(range(n)):
        raise SystemExit(f"--peers must list clinics 0..{n - 1} including this clinic ({own})")
    if len(peers) < t or (t == n and len(peers) != n):
        raise SystemExit(f"a round needs updates of at least {t} of {n} clinics; --peers lists {len(peers)}")
    return peers


def _sig_context(party, rnd):
    return f"update|party={party}|round={rnd}"


# ------------------------------------------------------------------ checks against a participant (participant_checks)
def _checks(cons):
    return _threshold(cons) and bool(cons.get("participant_checks"))


def _declared(meta, what="update"):
    n = meta.get("n_images")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise SystemExit(f"{what} of clinic {meta.get('party')}: no valid declared number of images (n_images)")
    return n


def _upd_context(cons, meta):
    """Signature context of an update; with participant checks the declared number of images is bound into it, so
    the server cannot change it."""
    c = _sig_context(meta["party"], meta["round"])
    return c + f"|n={_declared(meta)}" if _checks(cons) else c


def _ann_context(party, rnd):
    return f"announce|party={party}|round={rnd}"


def _isolated(counts, n_parties, m):
    """counts: {clinic: declared images} of the clinics in a sum. Returns (v, j, rest) if, for a clinic v with images,
    the clinics other than v and j hold fewer than m images (j, also one outside the sum, would learn v's statistics
    nearly alone from the decrypted sum); None otherwise."""
    tot = sum(counts.values())
    for v, nv in sorted(counts.items()):
        if nv <= 0:
            continue
        for j in range(n_parties):
            if j != v and tot - nv - counts.get(j, 0) < m:
                return v, j, tot - nv - counts.get(j, 0)
    return None


def _isolation_msg(iso, m):
    v, j, rest = iso
    return (f"clinic {j} would get the statistics of clinic {v} (nearly) alone: the other clinics declared {rest} "
            f"images, fewer than min_others = {m}")


def _blocked(a):
    p = os.path.join(a.state, "blocked.json")
    if os.path.exists(p):
        b = json.load(open(p, encoding="utf-8"))
        raise SystemExit(f"this clinic is blocked: {b['reason']} (round {b['round']}). Some clinic sent statistics "
                         "that do not match what it declared; the consortium has to be set up again")


def _verify_announcements(a, cons, own, rnd, n_own, parties):
    """The signed announcements of round rnd of exactly `parties`; returns {clinic: declared images}."""
    counts = {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in a.announcements:
            try:
                rec = json.load(open(f, encoding="utf-8"))
                q, r, n = int(rec["party"]), int(rec["round"]), rec["n_images"]
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"{f}: not an announcement ({e})") from e
            if r != rnd:
                raise SystemExit(f"{f}: announcement of round {r}, this clinic is at round {rnd}")
            if q in counts:
                raise SystemExit(f"two announcements of clinic {q}")
            _declared({"n_images": n, "party": q}, "announcement")
            msg = os.path.join(tmp, f"a{q}.txt")
            with open(msg, "w") as fh:
                fh.write(f"n={n}")
            sig = os.path.join(tmp, f"a{q}.sig")
            with open(sig, "wb") as fh:
                fh.write(bytes.fromhex(rec.get("sig", "")))
            try:
                mhe.run("verify", "-dir", a.dir, "-state", a.state, "-party", q, "-in", msg,
                        "-context", _ann_context(q, r), "-sig", sig)
                if KA.pqsig(cons):
                    KA.verify_blob(a.dir, a.state, q, msg, "mldsa|" + _ann_context(q, r),
                                   bytes.fromhex(rec.get("mldsa", "")))
            except (RuntimeError, ValueError) as e:
                raise SystemExit(f"{f}: invalid signature of clinic {q} ({str(e).strip()})") from e
            counts[q] = n
    if sorted(counts) != sorted(parties):
        raise SystemExit(f"announcements of clinics {sorted(counts)}, the round has clinics {sorted(parties)}")
    if counts[own] != n_own:
        raise SystemExit(f"this clinic announced {counts[own]} images, its features now hold {n_own} new ones: "
                         "announce again")
    return counts


def _select(a, cons):
    """The clinic's new images: those not in an update before (ledger) and not repeated."""
    d = cons["feature_dim"]
    ledger = os.path.join(a.state, "submitted.txt")
    seen = set(open(ledger).read().split()) if os.path.exists(ledger) else set()
    if a.empty:
        return np.zeros((0, d)), np.zeros(0, dtype=np.int64), [], 0
    X, y = _load_features(a.features, cons)
    h = _row_hashes(X)
    keep = np.array([x not in seen for x in h], dtype=bool)
    first = {}
    for i, x in enumerate(h):
        if keep[i] and x in first:
            keep[i] = False
        first.setdefault(x, i)
    return feature_map(X[keep]), y[keep], [x for x, k in zip(h, keep) if k], int((~keep).sum())


def cmd_announce(a):
    cons = _cons(a)
    if not _checks(cons):
        raise SystemExit("announce is for threshold consortia with participant checks (made by init of this version)")
    os.makedirs(a.state, exist_ok=True)
    _blocked(a)
    _auth(a, cons)
    own, rnd = _party(a), _load_model(a, cons)["rounds"] + 1
    n = len(_select(a, cons)[1])
    rec = {"party": own, "round": rnd, "n_images": n}
    with tempfile.TemporaryDirectory() as tmp:
        msg, sig = os.path.join(tmp, "a.txt"), os.path.join(tmp, "a.sig")
        with open(msg, "w") as fh:
            fh.write(f"n={n}")
        mhe.run("sign", "-state", a.state, "-in", msg, "-context", _ann_context(own, rnd), "-out", sig)
        rec["sig"] = _read(sig).hex()
        if KA.pqsig(cons):
            rec["mldsa"] = KA.sign_blob(a.state, msg, "mldsa|" + _ann_context(own, rnd)).hex()
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print(f"clinic {own}: {n} new images announced for round {rnd} -> {a.out}")


def _mhe_sum(a, tmp, update_files, cons, verify=True):
    """Verify the clinics' updates and add them.

    Every update must carry a valid signature of the clinic it claims to come from,
    the clinics must be distinct and the round must be the same, so a server cannot
    substitute, duplicate or replay ciphertexts. A sum over fewer than t clinics is
    refused because it would reveal individual contributions.
    Returns (sum file, metas, sum digest, round, update digests).
    """
    n, t = cons["parties"], _t(cons)
    if t == n and len(update_files) != n:
        raise SystemExit(f"updates of ALL {n} clinics are required, got {len(update_files)}")
    if not t <= len(update_files) <= n:
        raise SystemExit(f"updates of at least {t} of {n} clinics are required, got {len(update_files)}")
    cts, metas, hashes, parties, rounds = [], [], [], set(), set()
    for i, f in enumerate(update_files):
        blobs, meta = hf.load_update(f)
        if meta.get("scheme") != "threshold" or len(blobs) != 2:
            raise SystemExit(f"{f}: not a threshold-mode update")
        path = os.path.join(tmp, f"u{i}.ct")
        with open(path, "wb") as fh:
            fh.write(blobs[0])
        if verify:
            sig = os.path.join(tmp, f"u{i}.sig")
            with open(sig, "wb") as fh:
                fh.write(blobs[1])
            try:
                mhe.run("verify", "-dir", a.dir, *(["-state", a.state] if getattr(a, "state", None) else []),
                        "-party", meta["party"], "-in", path,
                        "-context", _upd_context(cons, meta), "-sig", sig)
            except RuntimeError as e:
                raise SystemExit(f"{f}: {e}") from e
        if meta["party"] in parties:
            raise SystemExit(f"two updates from clinic {meta['party']}")
        parties.add(meta["party"])
        rounds.add(meta["round"])
        hashes.append(hashlib.sha256(blobs[0]).hexdigest())
        cts.append(path)
        metas.append(meta)
    if not parties <= set(range(n)) or (t == n and parties != set(range(n))):
        raise SystemExit("an update of some consortium clinic is missing")
    if len(rounds) != 1:
        raise SystemExit(f"updates belong to different rounds: {sorted(rounds)}")
    if len({(m["n_floats"], m["feature_dim"], m["n_classes"]) for m in metas}) != 1:
        raise SystemExit("incompatible updates (different sizes)")
    out = os.path.join(tmp, "sum.ct")
    mhe.run("add", "-dir", a.dir, "-out", out, *cts)
    return out, metas, hashlib.sha256(_read(out)).hexdigest(), rounds.pop(), hashes


def _metas(update_files):
    return [hf.load_update(f)[1] for f in update_files]


# ------------------------------------------------------------- commit, then reveal decryption shares (share_commit)
def _commit_on(cons):
    return _threshold(cons) and bool(cons.get("share_commit"))


def _commit_context(party, rnd):
    return f"share-commit|party={party}|round={rnd}"


def _commit_message(rec):
    """The signed bytes of a commitment: its fields without the signatures, canonical JSON."""
    return json.dumps({k: rec[k] for k in ("party", "round", "sum_sha256", "share_sha256", "active")},
                      sort_keys=True, separators=(",", ":")).encode()


def _receipt_context(party, rnd):
    return f"share-reveal|party={party}|round={rnd}"


def _receipt_message(party, rnd, digest, com):
    """The signed bytes of a reveal receipt: the commitments a clinic verified before releasing its share."""
    return json.dumps({"party": party, "round": rnd, "sum_sha256": digest,
                       "seen": [[q, com[q]] for q in sorted(com)]}, sort_keys=True, separators=(",", ":")).encode()


def _sign_receipt(a, cons, own, rnd, digest, com):
    """{seen, seen_sig[, seen_mldsa]} for the metadata of the released share."""
    with tempfile.TemporaryDirectory() as tmp:
        mp, sp = os.path.join(tmp, "r.msg"), os.path.join(tmp, "r.sig")
        with open(mp, "wb") as fh:
            fh.write(_receipt_message(own, rnd, digest, com))
        mhe.run("sign", "-state", a.state, "-in", mp, "-context", _receipt_context(own, rnd), "-out", sp)
        out = {"seen": [[q, com[q]] for q in sorted(com)], "seen_sig": _read(sp).hex()}
        if KA.pqsig(cons):
            out["seen_mldsa"] = KA.sign_blob(a.state, mp, "mldsa|" + _receipt_context(own, rnd)).hex()
    return out


def _check_receipt(a, cons, f, meta, rnd, digest):
    """The commitments the releasing clinic verified, {clinic: share hash}, from its signed receipt."""
    q = meta.get("party")
    if not isinstance(q, int) or not 0 <= q < cons["parties"] or meta.get("round") != rnd:
        raise SystemExit(f"{f}: share without a valid clinic and round; nothing applied")
    try:
        seen = {int(x): str(h) for x, h in meta["seen"]}
        msg = _receipt_message(q, rnd, digest, seen)
        with tempfile.TemporaryDirectory() as tmp:
            mp, sp = os.path.join(tmp, "r.msg"), os.path.join(tmp, "r.sig")
            with open(mp, "wb") as fh:
                fh.write(msg)
            with open(sp, "wb") as fh:
                fh.write(bytes.fromhex(meta.get("seen_sig", "")))
            mhe.run("verify", "-dir", a.dir, "-state", a.state, "-party", q, "-in", mp,
                    "-context", _receipt_context(q, rnd), "-sig", sp)
            if KA.pqsig(cons):
                KA.verify_blob(a.dir, a.state, q, mp, "mldsa|" + _receipt_context(q, rnd),
                               bytes.fromhex(meta.get("seen_mldsa", "")))
    except (RuntimeError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"{f}: the share of clinic {q} carries no valid signed receipt of the commitments it "
                         "verified; nothing applied") from e
    return q, seen


def _round_set(cons, metas):
    """The one decrypting set a sum allows: the t lowest-indexed clinics whose updates are in it (all N with N-of-N).
    A single set per sum: if a clinic could join a second set of the same sum, it would learn the sum from the first
    (once the others reveal) and commit to a forged share in the second."""
    n, t = cons["parties"], _t(cons)
    return sorted({int(m["party"]) for m in metas})[:t] if t < n else list(range(n))


def _plain_share_path(a, rnd):
    return os.path.join(a.state, f"share_plain_round_{rnd}.bin")


def _verify_commits(a, cons, files, digest, rnd, active=None):
    """Signed commitments of the decrypting set for this sum: {clinic: SHA-256 of its plain share}. Every clinic of
    the set (all clinics, or the t clinics of --active) must have exactly one valid commitment for the same sum and
    round; a commitment is checked against the committing clinic's pinned Ed25519 key (and ML-DSA key with hybrid
    signatures)."""
    n, t = cons["parties"], _t(cons)
    out, sets = {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            try:
                rec = json.load(open(f, encoding="utf-8"))
                q = rec["party"]
                msg = _commit_message(rec)
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"{f}: not a share commitment ({e})") from e
            if not isinstance(q, int) or not 0 <= q < n or q in out:
                raise SystemExit(f"{f}: clinic {q} unknown or committed twice")
            if rec["round"] != rnd or rec["sum_sha256"] != digest:
                raise SystemExit(f"{f}: commitment of clinic {q} is for another sum or round (round {rec['round']}); "
                                 "no share is released for this sum")
            mp, sp = os.path.join(tmp, f"c{q}.msg"), os.path.join(tmp, f"c{q}.sig")
            with open(mp, "wb") as fh:
                fh.write(msg)
            try:
                with open(sp, "wb") as fh:
                    fh.write(bytes.fromhex(rec.get("sig", "")))
                mhe.run("verify", "-dir", a.dir, "-state", a.state, "-party", q, "-in", mp,
                        "-context", _commit_context(q, rnd), "-sig", sp)
                if KA.pqsig(cons):
                    KA.verify_blob(a.dir, a.state, q, mp, "mldsa|" + _commit_context(q, rnd),
                                   bytes.fromhex(rec.get("mldsa", "")))
            except (RuntimeError, ValueError) as e:
                raise SystemExit(f"{f}: INVALID signature on the commitment of clinic {q}; no share is released "
                                 "for this sum") from e
            out[q] = rec["share_sha256"]
            sets.add(tuple(rec["active"]))
    want = tuple(sorted(active)) if active else tuple(range(n))
    if len(sets) != 1 or sets.pop() != want or sorted(out) != list(want) or len(out) != (t if t < n else n):
        raise SystemExit(f"commitments of clinics {sorted(out)}; every clinic of the decrypting set {list(want)} must "
                         "commit to its share first; no share is released for this sum")
    return out


def cmd_decshare(a):
    cons = _cons(a)
    if not _threshold(cons):
        raise SystemExit("decshare is for --scheme threshold")
    model = _load_model(a, cons)
    own = os.path.join(a.state, "last_update.txt")
    own_round, own_hash = (open(own).read().split() if os.path.exists(own) else (0, ""))
    n, t = cons["parties"], _t(cons)
    extra = []
    _blocked(a)
    _auth(a, cons)
    with tempfile.TemporaryDirectory() as tmp:
        sum_ct, metas, digest, rnd, hashes = _sum_auth(a, tmp, a.updates, cons)
        if t < n:
            want = _round_set(cons, metas)
            if a.active and sorted(set(a.active)) != want:
                raise SystemExit(f"this sum may be decrypted only by clinics {want} (the {t} lowest-indexed clinics "
                                 f"whose updates are in it), not by {sorted(set(a.active))}; a second decrypting set "
                                 "of the same sum is refused; no share issued")
            if _party(a) not in want:
                raise SystemExit(f"this clinic is not in the decrypting set {want} of this sum; no share issued")
            a.active = want
            extra = ["-active", ",".join(map(str, want))]
        if _checks(cons):
            iso = _isolated({m["party"]: _declared(m) for m in metas}, n, cons.get("min_others", 1))
            if iso:
                raise SystemExit(_isolation_msg(iso, cons.get("min_others", 1)) + "; no share issued")
        elif _threshold(cons):
            print("note: consortium made by an older version, no participant checks (thin rounds are not refused)")
        if rnd != model["rounds"] + 1:
            raise SystemExit(f"the updates are from round {rnd}, this clinic is at round "
                             f"{model['rounds'] + 1}; old ciphertexts are not decrypted")
        if int(own_round) == rnd and own_hash not in hashes:
            raise SystemExit("this clinic's own update is not in the sum; no share issued")
        if int(own_round) != rnd and t == n:
            raise SystemExit("this clinic has not sent an update in the current round (encrypt)")
        pf = os.path.join(a.state, f"mask_peers_round_{rnd}.txt")
        if cons.get("pairmask") and int(own_round) == rnd:
            if not os.path.exists(pf):
                raise SystemExit(f"no record of the clinics this clinic masked its round-{rnd} update for; "
                                 "no share issued")
            sets = [sorted(int(x) for x in ln.split()) for ln in open(pf).read().splitlines() if ln.strip()]
            peers = sets[-1]
            got = sorted(int(m["party"]) for m in _metas(a.updates))
            if got != peers:
                raise SystemExit(f"the sum holds updates of clinics {got}, but this clinic masked its update "
                                 f"for clinics {peers}: the masks would not cancel; no share issued")
        mark = os.path.join(a.state, f"share_round_{rnd}.txt")
        if os.path.exists(mark) and open(mark).read().strip() != digest:
            raise SystemExit("a share for a DIFFERENT sum was already issued in this round")
        with open(mark, "w") as fh:
            fh.write(digest)
        if _commit_on(cons):
            _commit_share(a, cons, sum_ct, digest, rnd, extra)
            return
        sh = os.path.join(tmp, "share.bin")
        # sealed for every clinic: the server that relays the shares cannot combine them
        if _pqon(cons):
            _pq_ready(a, cons)
            plain = os.path.join(tmp, "share_plain.bin")
            mhe.run("decshare", "-dir", a.dir, "-state", a.state, "-in", sum_ct, "-out", plain, *extra)
            _pq("hseal", "-dir", a.dir, "-state", a.state, "-to", "all", "-in", plain, "-out", sh)
        else:
            mhe.run("decshare", "-dir", a.dir, "-state", a.state, "-in", sum_ct, "-out", sh, "-seal", *extra)
        hf.save_update(a.out, [_read(sh)], {"scheme": "threshold", "sum_sha256": digest, "pq": _pqon(cons),
                                            "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"decryption share for the sum of {len(a.updates)} clinics -> {a.out} "
          f"({os.path.getsize(a.out) / 1024 ** 2:.2f} MB)")


def _commit_share(a, cons, sum_ct, digest, rnd, extra):
    """share_commit: keep the plain share in the private state, publish only a signed commitment to it."""
    own = _party(a)
    active = sorted(set(a.active)) if a.active else list(range(cons["parties"]))
    plain, info = _plain_share_path(a, rnd), _plain_share_path(a, rnd) + ".json"
    if not (os.path.exists(plain) and os.path.exists(info) and json.load(open(info))["sum_sha256"] == digest
            and json.load(open(info))["active"] == active):
        mhe.run("decshare", "-dir", a.dir, "-state", a.state, "-in", sum_ct, "-out", plain, *extra)
        with open(info, "w") as fh:
            json.dump({"sum_sha256": digest, "active": active}, fh)
    t0 = time.perf_counter()
    rec = {"kind": "share_commit", "party": own, "round": rnd, "sum_sha256": digest,
           "share_sha256": hashlib.sha256(_read(plain)).hexdigest(), "active": active}
    with tempfile.TemporaryDirectory() as tmp:
        mp, sp = os.path.join(tmp, "c.msg"), os.path.join(tmp, "c.sig")
        with open(mp, "wb") as fh:
            fh.write(_commit_message(rec))
        mhe.run("sign", "-state", a.state, "-in", mp, "-context", _commit_context(own, rnd), "-out", sp)
        rec["sig"] = _read(sp).hex()
        if KA.pqsig(cons):
            rec["mldsa"] = KA.sign_blob(a.state, mp, "mldsa|" + _commit_context(own, rnd)).hex()
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print(f"commitment to this clinic's decryption share for the sum of {len(a.updates)} clinics -> {a.out} "
          f"(commit {time.perf_counter() - t0:.3f} s); run reveal once every clinic of the set has committed")


def cmd_reveal(a):
    """share_commit: release the sealed share only after every clinic of the decrypting set has committed to its
    share for the same sum, so no clinic can choose its share after seeing the others'."""
    cons = _cons(a)
    if not _commit_on(cons):
        raise SystemExit("reveal is for threshold consortia with share commitments (made by init of this version)")
    model = _load_model(a, cons)
    _blocked(a)
    _auth(a, cons)
    with tempfile.TemporaryDirectory() as tmp:
        _, metas, digest, rnd, _ = _sum_auth(a, tmp, a.updates, cons)
        if rnd != model["rounds"] + 1:
            raise SystemExit(f"the updates are from round {rnd}, this clinic is at round {model['rounds'] + 1}")
        plain, info = _plain_share_path(a, rnd), _plain_share_path(a, rnd) + ".json"
        if not (os.path.exists(plain) and os.path.exists(info)) or json.load(open(info))["sum_sha256"] != digest:
            raise SystemExit("this clinic has not committed to a share for this sum (run decshare first)")
        if json.load(open(info))["active"] != _round_set(cons, metas):
            raise SystemExit(f"this sum may be decrypted only by clinics {_round_set(cons, metas)}; nothing released")
        t0 = time.perf_counter()
        com = _verify_commits(a, cons, a.commits, digest, rnd, json.load(open(info))["active"])
        own = _party(a)
        if com.get(own) != hashlib.sha256(_read(plain)).hexdigest():
            raise SystemExit("this clinic's own commitment is missing or differs from its share")
        seen_f = _plain_share_path(a, rnd) + ".seen.json"
        if os.path.exists(seen_f):
            old = json.load(open(seen_f, encoding="utf-8"))
            if old["sum_sha256"] == digest and {int(q): h for q, h in old["seen"]} != com:
                raise SystemExit("this clinic already released its share under other commitments for this sum; "
                                 "a commitment changed after the release (re-signed); nothing released")
        receipt = _sign_receipt(a, cons, own, rnd, digest, com)
        with open(seen_f, "w", encoding="utf-8") as fh:
            json.dump({"sum_sha256": digest, "seen": receipt["seen"]}, fh)
        sh = os.path.join(tmp, "share.bin")
        if _pqon(cons):
            _pq_ready(a, cons)
            _pq("hseal", "-dir", a.dir, "-state", a.state, "-to", "all", "-in", plain, "-out", sh)
        else:
            mhe.run("seal", "-dir", a.dir, "-state", a.state, "-in", plain, "-out", sh)
        dt = time.perf_counter() - t0
        hf.save_update(a.out, [_read(sh)], {"scheme": "threshold", "sum_sha256": digest, "pq": _pqon(cons),
                                            "party": own, "round": rnd, **receipt,
                                            "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"decryption share released after {len(com)} valid commitments -> {a.out} (reveal {dt:.3f} s)")


def cmd_features(a):
    from PIL import Image

    from apps.featurizer import Featurizer
    cons = _cons(a)
    classes = cons["classes"]
    paths, labels, skipped = [], [], []
    for sub in sorted(os.listdir(a.images)):
        d = os.path.join(a.images, sub)
        if not os.path.isdir(d):
            continue
        if sub not in classes:
            skipped.append(sub)
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        if a.shard:
            i, n = (int(x) for x in a.shard.split("/"))
            files = files[i - 1::n]
        if a.limit:
            files = files[:a.limit]
        paths += [os.path.join(d, f) for f in files]
        labels += [classes.index(sub)] * len(files)
    if skipped:
        print(f"  skipped sub-folders that are not consortium classes: {skipped}")
    if not paths:
        raise SystemExit("no images found: expected sub-folders named after the consortium classes")
    fz = Featurizer()
    ch = cons["channels"]
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            imgs.append(fz.to_medmnist(im, ch, downscale=cons["downscale_to_28"]).copy())
    F = fz.features(imgs, ch)
    np.savez_compressed(a.out, X=F, y=np.asarray(labels, dtype=np.int64),
                        classes=np.asarray(classes))
    cnt = np.bincount(labels, minlength=len(classes))
    print(f"features: {len(paths)} images -> {a.out}; per class: "
          + ", ".join(f"{c}={n}" for c, n in zip(classes, cnt)))


def _load_features(path, cons):
    with np.load(path, allow_pickle=False) as d:
        X, y = d["X"], d["y"].astype(np.int64)
        if "classes" in d.files and [str(c) for c in d["classes"]] != cons["classes"]:
            raise SystemExit("the classes in the feature file differ from the consortium classes")
    if X.ndim != 2 or X.shape[1] != cons["feature_dim"]:
        raise SystemExit(f"expected {cons['feature_dim']}-d features, got {X.shape}")
    if len(y) and (y.min() < 0 or y.max() >= len(cons["classes"])):
        raise SystemExit("label outside the consortium classes")
    if not np.all(np.isfinite(X)):
        raise SystemExit("NaN or Inf in the features")
    return X, y


def cmd_encrypt(a):
    cons = _cons(a)
    d, K = cons["feature_dim"], len(cons["classes"])
    os.makedirs(a.state, exist_ok=True)
    # Every image enters the statistics once: resending it would bias the sums
    # and break the DP accounting.
    ledger = os.path.join(a.state, "submitted.txt")
    if getattr(a, "announcements", None) and not _checks(cons):
        raise SystemExit("--announcements is for threshold consortia with participant checks")
    if _threshold(cons):
        _blocked(a)
    if a.peers and not (_threshold(cons) and cons.get("pairmask")):
        raise SystemExit("--peers is only for threshold consortia with pairwise masks")
    # An image counts as sent once it is in a masked update, even if its round is later repeated with another set
    # of clinics and this update never enters an applied sum. Sending the same images again in the repeated round
    # would give two updates with the same content: a deviating clinic that decrypts both sums (possible for
    # t < N, where t other clinics suffice) would get the dropped clinic's update as their difference.
    F, y, new_h, skipped = _select(a, cons)
    if skipped:
        print(f"  {skipped} images were submitted before and are skipped")
    G_own, C_own = client_stats(F, y, K)
    v = pack(G_own, C_own)
    meta = {"n_floats": int(len(v)), "feature_dim": d, "n_classes": K, "dp": None,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.dp_eps:
        z = noise_for_epsilon(1.0, 1, a.dp_delta, a.dp_eps)
        sigma = z * SENSITIVITY
        v = v + np.random.default_rng().normal(0.0, sigma, v.shape)
        meta["dp"] = {"eps": epsilon(1.0, z, 1, a.dp_delta)[0], "delta": a.dp_delta, "sigma": sigma}
    meta["scheme"] = cons.get("scheme", "single")
    peers, rec = None, None
    if _threshold(cons):
        meta["party"] = _party(a)
        meta["round"] = _load_model(a, cons)["rounds"] + 1
        _auth(a, cons)
        if _checks(cons):
            meta["n_images"] = int(len(y))
            if a.announcements:
                # before anything is encrypted or recorded: a thin round is postponed, nothing is spent
                rnd_peers = sorted(set(a.peers)) if a.peers else list(range(cons["parties"]))
                counts = _verify_announcements(a, cons, meta["party"], meta["round"], len(y), rnd_peers)
                iso = _isolated(counts, cons["parties"], cons.get("min_others", 1))
                if iso:
                    m_o = cons.get("min_others", 1)
                    raise SystemExit(f"round {meta['round']} postponed: " + _isolation_msg(iso, m_o)
                                     + "; nothing encrypted or recorded, announce again when more clinics have new "
                                     "images")
            else:
                print("note: no --announcements: a thin round is refused only at decshare and then cannot be repeated "
                      "with other updates; announce first")
        with tempfile.TemporaryDirectory() as tmp:
            mhe.write_vec(os.path.join(tmp, "v.f64"), v)
            mhe.run("encrypt", "-dir", a.dir, "-in", os.path.join(tmp, "v.f64"),
                    "-out", os.path.join(tmp, "v.ct"))
            if cons.get("pairmask"):
                peers = _mask_peers(a, cons, meta["party"])
                rec = os.path.join(a.state, f"mask_peers_round_{meta['round']}.txt")
                used = open(rec).read().splitlines() if os.path.exists(rec) else []
                if " ".join(map(str, peers)) in used:
                    raise SystemExit(f"this clinic already sent a masked update for round {meta['round']} and clinics "
                                     f"{peers}: send the same update file again (a second update under the same "
                                     "masks would reveal the difference of the two)")
                mhe.run_helper("pairmask", "-dir", a.dir, "-state", a.state, "-round", meta["round"],
                               "-peers", ",".join(map(str, peers)), "-in", os.path.join(tmp, "v.ct"),
                               "-out", os.path.join(tmp, "v.ct"))
                if _pqon(cons):          # second layer from the ML-KEM pair secrets
                    _pq_ready(a, cons)
                    _pq("mask", "-dir", a.dir, "-state", a.state, "-round", meta["round"],
                        "-peers", ",".join(map(str, peers)), "-in", os.path.join(tmp, "v.ct"),
                        "-out", os.path.join(tmp, "v.ct"))
            mhe.run("sign", "-state", a.state, "-in", os.path.join(tmp, "v.ct"),
                    "-context", _upd_context(cons, meta),
                    "-out", os.path.join(tmp, "v.sig"))
            blobs = [_read(os.path.join(tmp, "v.ct")), _read(os.path.join(tmp, "v.sig"))]
            if KA.pqsig(cons):
                meta["mldsa"] = KA.sign_blob(a.state, os.path.join(tmp, "v.ct"),
                                             "mldsa|" + _upd_context(cons, meta)).hex()
        n_ct = -(-len(v) // 4096)
    else:
        # the clinic's own context holds the public key: public.ctx lies with the server and could be substituted
        sec = os.path.join(a.dir, "secret.ctx")
        if not os.path.exists(sec):
            raise SystemExit(f"single-key mode: {sec} not found; a clinic encrypts under its own key (secret.ctx), not "
                             "under public.ctx, which the server could replace")
        ctx = hf.load_context(_read(sec))
        blobs = hf.encrypt_vector(ctx, v)
        n_ct = len(blobs)
    hf.save_update(a.out, blobs, meta)
    # the records are written only after the update is saved, so a failed encrypt can be repeated
    if _threshold(cons):
        with open(os.path.join(a.state, "last_update.txt"), "w") as fh:
            fh.write(f"{meta['round']} {hashlib.sha256(blobs[0]).hexdigest()}")
        # the clinic's own statistics of the round (no DP noise), for apply --holdout
        np.savez(os.path.join(a.state, f"own_round_{meta['round']}.npz"), G=G_own, C=C_own)
    if rec:
        with open(rec, "a") as fh:
            fh.write(" ".join(map(str, peers)) + "\n")
    with open(ledger, "a") as f:
        f.write("".join(x + "\n" for x in new_h))
    print(f"encrypted: {len(y)} images, {len(v)} values, {n_ct} ciphertexts, "
          f"{os.path.getsize(a.out) / 1024 ** 2:.2f} MB -> {a.out}"
          + (f"; DP: eps = {meta['dp']['eps']:.2f}, sigma = {meta['dp']['sigma']:.2f}" if meta["dp"] else ""))


def cmd_aggregate(a):
    cons = _cons(a)
    if _threshold(cons):
        with tempfile.TemporaryDirectory() as tmp:
            sum_ct, metas, _, _, _ = _sum_auth(a, tmp, a.updates, cons)
            hf.save_update(a.out, [_read(sum_ct)], dict(metas[0], n_clinics=len(metas),
                                                        dp=[m["dp"] for m in metas]))
        print(f"server: added {len(a.updates)} updates, no keys on the server -> {a.out}")
        return
    ctx = hf.load_context(_read(os.path.join(a.dir, "public.ctx")))
    if hf.has_secret_key(ctx):
        raise SystemExit("the server context contains a secret key")
    ups, metas = zip(*(hf.load_update(p) for p in a.updates))
    if len({(m["n_floats"], m["feature_dim"], m["n_classes"]) for m in metas}) != 1:
        raise SystemExit("incompatible updates (different sizes)")
    t0 = time.perf_counter()
    total = hf.add_ciphertexts(ctx, list(ups))
    meta = dict(metas[0], n_clinics=len(ups), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                dp=[m["dp"] for m in metas])
    hf.save_update(a.out, total, meta)
    print(f"server: added {len(ups)} updates of {len(total)} ciphertexts in "
          f"{(time.perf_counter() - t0) * 1000:.0f} ms, server holds no secret key -> {a.out}")


def _model_path(a):
    return os.path.join(a.state, "model.npz")


def _load_model(a, cons):
    p = _model_path(a)
    d, K = cons["feature_dim"], len(cons["classes"])
    if not os.path.exists(p):
        return {"G": np.zeros((d, d)), "C": np.zeros((d, K)), "rounds": 0, "noise_var": 0.0,
                "applied": [], "sources": []}
    with np.load(p, allow_pickle=False) as m:
        return {"G": m["G"], "C": m["C"], "rounds": int(m["rounds"]),
                "noise_var": float(m["noise_var"]),
                "applied": [str(x) for x in m["applied"]],
                "sources": [str(x) for x in m["sources"]] if "sources" in m.files else []}


def _lam_eff(model, cons):
    # regularisation covering the spectrum of the accumulated DP noise
    return cons["lam"] + 2.0 * np.sqrt(model["noise_var"] * cons["feature_dim"])


def cmd_apply(a):
    cons = _cons(a)
    d, K = cons["feature_dim"], len(cons["classes"])
    os.makedirs(a.state, exist_ok=True)
    model = _load_model(a, cons)
    dup = "this sum was already applied; applying it again would double the statistics"
    if _threshold(cons):
        if not a.updates or not a.shares:
            raise SystemExit("threshold mode: apply --updates <updates> --shares <decryption shares>")
        _blocked(a)
        _auth(a, cons)
        with tempfile.TemporaryDirectory() as tmp:
            sum_ct, metas, digest, rnd, _ = _sum_auth(a, tmp, a.updates, cons)
            if digest in model["applied"] or rnd != model["rounds"] + 1:
                raise SystemExit(dup if digest in model["applied"] else
                                 f"updates of round {rnd}, the model expects round {model['rounds'] + 1}")
            if len(a.shares) != _t(cons):
                raise SystemExit(f"exactly {_t(cons)} decryption shares are required, got {len(a.shares)}")
            files = []
            com = None
            if _commit_on(cons):
                if not a.commits:
                    raise SystemExit("this consortium commits to decryption shares: apply also needs --commits")
                t0 = time.perf_counter()
                want = _round_set(cons, metas)
                given = json.load(open(a.commits[0], encoding="utf-8")).get("active")
                if given != want:
                    raise SystemExit(f"commitments of the decrypting set {given}, but this sum may be decrypted only "
                                     f"by clinics {want} (the {_t(cons)} lowest-indexed clinics whose updates are in "
                                     "it): a second decrypting set of the same sum; nothing applied")
                com = _verify_commits(a, cons, a.commits, digest, rnd, want)
                authors, resigned, witnesses = set(), set(), set()
            for i, f in enumerate(a.shares):
                bl, sm = hf.load_update(f)
                if sm.get("sum_sha256") != digest:
                    raise SystemExit(f"{f}: share issued for a different sum")
                if bool(sm.get("pq")) != _pqon(cons):
                    raise SystemExit(f"{f}: share {'with' if sm.get('pq') else 'without'} the post-quantum layer, "
                                     "the consortium " + ("uses it" if _pqon(cons) else "does not"))
                files.append(os.path.join(tmp, f"s{i}.bin"))
                with open(files[-1], "wb") as fh:
                    fh.write(bl[0])
                if _pqon(cons):
                    _pq("hopen", "-state", a.state, "-in", files[-1], "-out", files[-1] + ".open")
                    files[-1] += ".open"
                elif com is not None:
                    mhe.run("open", "-state", a.state, "-in", files[-1], "-out", files[-1] + ".open")
                    files[-1] += ".open"
                if com is not None:
                    q, seen = _check_receipt(a, cons, f, sm, rnd, digest)
                    if q not in com or q in authors:
                        raise SystemExit(f"{f}: a share of clinic {q}, which is not in the decrypting set or released "
                                         "twice; nothing applied")
                    authors.add(q)
                    diff = {x for x in set(com) | set(seen) if com.get(x) != seen.get(x)}
                    if diff:
                        resigned |= diff
                        witnesses.add(q)
                    elif hashlib.sha256(_read(files[-1])).hexdigest() != com[q]:
                        raise SystemExit(f"no released share matches the commitment of clinic(s) [{q}]: that clinic "
                                         "released a share different from the one it committed to (a forged share); "
                                         "nothing applied")
            if com is not None and resigned:
                raise SystemExit(f"the commitments of clinic(s) {sorted(resigned)} differ from the ones clinic(s) "
                                 f"{sorted(witnesses)} verified before releasing their shares: a commitment was "
                                 "re-signed after the others revealed; nothing applied")
            if com is not None and authors != set(com):
                raise SystemExit(f"no released share matches the commitment of clinic(s) {sorted(set(com) - authors)}: "
                                 "that clinic released no share; nothing applied")
            if com is not None:
                print(f"shares match the commitments of clinics {sorted(com)} "
                      f"(checks {time.perf_counter() - t0:.3f} s)")
            if _pqon(cons) or com is not None:
                mhe.run("combinedec", "-dir", a.dir, "-in", sum_ct, "-out", os.path.join(tmp, "v.f64"), *files)
            else:
                mhe.run("combinedec", "-dir", a.dir, "-state", a.state, "-in", sum_ct, "-out",
                        os.path.join(tmp, "v.f64"), *files)
            v = mhe.read_vec(os.path.join(tmp, "v.f64"))
        meta = dict(metas[0], dp=[m["dp"] for m in metas])
        # Every image adds at most 1 to each statistic (||f|| = 1). A sum that is not the honest sum of the round
        # (a cancelled or replayed ciphertext under pairwise masks) decrypts to values of order 2^80 or more.
        if not np.all(np.isfinite(v)) or np.abs(v).max() > 1e9:
            big = np.abs(v[np.isfinite(v)]).max() if np.isfinite(v).any() else np.inf
            raise SystemExit(f"the sum does not decrypt to statistics (values up to {big:.1e}): some update is not "
                             "a fresh masked encryption of the round, e.g. a cancelled or replayed ciphertext; "
                             "nothing applied")
        if _checks(cons):
            _count_check(a, cons, v, metas, rnd)
            _sum_check(a, cons, v, metas, rnd)
    else:
        if not a.sum:
            raise SystemExit("apply --sum <file from the server> is required")
        ctx = hf.load_context(_read(os.path.join(a.dir, "secret.ctx")))
        blobs, meta = hf.load_update(a.sum)
        digest = hashlib.sha256(b"".join(blobs)).hexdigest()
        if digest in model["applied"]:
            raise SystemExit(dup)
        v = hf.decrypt_vector(ctx, blobs, meta["n_floats"])
    dG, dC = unpack(v, d, K)
    dvar = sum(m["sigma"] ** 2 for m in (meta.get("dp") or []) if m)
    source = "joint"
    if getattr(a, "holdout", None):
        if not _threshold(cons):
            raise SystemExit("--holdout is for threshold consortia (the clinic's own statistics are kept there)")
        dG, dC, dvar, source = _accept(a, cons, model, dG, dC, dvar, rnd)
    model["G"] += dG
    model["C"] += dC
    model["rounds"] += 1
    model["noise_var"] += dvar
    model["applied"].append(digest)
    model["sources"] = model["sources"] + [""] * (model["rounds"] - 1 - len(model["sources"])) + [source]
    np.savez_compressed(_model_path(a), G=model["G"], C=model["C"], rounds=model["rounds"],
                        noise_var=model["noise_var"], applied=np.asarray(model["applied"]),
                        sources=np.asarray(model["sources"]))
    if _threshold(cons):                     # the clinic's own statistics of the applied rounds (for --holdout)
        (Gr, Cr), (Gc, Cc) = _own(a, cons, rnd)
        np.savez(os.path.join(a.state, "own_cum.npz"), G=Gc + Gr, C=Cc + Cr)
    n = float(np.trace(model["G"]))
    print(f"model updated: {model['rounds']} exchanges, ~{n:.0f} images in the statistics, "
          f"lambda = {_lam_eff(model, cons):.3g} -> {_model_path(a)}")


def _count_check(a, cons, v, metas, rnd):
    """trace(G) of a sum of unit-norm features is its number of images: compare with the declared counts."""
    d = cons["feature_dim"]
    iu = np.triu_indices(d)
    tr = float(v[:len(iu[0])][iu[0] == iu[1]].sum())
    tot = sum(_declared(m) for m in metas)
    var = sum(m["dp"]["sigma"] ** 2 for m in metas if m.get("dp"))
    tol = 1e-6 * tot + 1e-3 + 6.0 * np.sqrt(d * var)
    if abs(tr - tot) > tol:
        reason = (f"the decrypted sum holds {tr:.3f} images (trace of G), the clinics declared {tot} "
                  f"(tolerance {tol:.3g})")
        with open(os.path.join(a.state, "blocked.json"), "w", encoding="utf-8") as fh:
            json.dump({"round": rnd, "reason": reason, "trace": tr, "declared": tot,
                       "declared_by_clinic": {str(m["party"]): _declared(m) for m in metas}}, fh)
        raise SystemExit(f"{reason}: some clinic sent other statistics than it declared; nothing applied, this "
                         "clinic is now blocked")
    print(f"count check: {tr:.3f} images in the sum, {tot} declared, tolerance {tol:.4g}")


def _sum_check(a, cons, v, metas, rnd):
    """C must be consistent with G and the declared count (core/sumcheck.py): sum of column norms and
    trace(C^T G^+ C) at most the declared total. A clinic that inflates its C (boosted poisoning) fails it."""
    G, C = unpack(v, cons["feature_dim"], len(cons["classes"]))
    tot = sum(_declared(m) for m in metas)
    var = sum(m["dp"]["sigma"] ** 2 for m in metas if m.get("dp"))
    ok, info = check_sum(G, C, tot, var)
    if not ok:
        if not info["psd_ok"]:
            reason = (f"G of the decrypted sum is not positive semidefinite (smallest eigenvalue "
                      f"{info['lambda_min']:.4g}, at least {-info['tol_eig']:.4g} allowed), which no images give")
        else:
            reason = (f"C of the decrypted sum is not consistent with G and the {tot} declared images (sum of column "
                      f"norms {info['col_norm_sum']:.3f}, trace(C^T G^-1 C) {info['quad']:.3f}; at most "
                      f"{tot + info['tol_col_norm']:.3f} and {tot + info['tol_quad']:.3f})")
        with open(os.path.join(a.state, "blocked.json"), "w", encoding="utf-8") as fh:
            json.dump({"round": rnd, "reason": reason, "sum_check": info,
                       "declared_by_clinic": {str(m["party"]): _declared(m) for m in metas}}, fh)
        raise SystemExit(f"{reason}: some clinic sent statistics that no labelled images of the declared counts "
                         "give (an inflated C or a forged G; which clinic can not be told); nothing applied, this "
                         "clinic is now blocked")
    print(f"sum check: column norms {info['col_norm_sum']:.3f}, trace(C^T G^-1 C) {info['quad']:.3f}, "
          f"{tot} declared")


def _own(a, cons, rnd):
    """This clinic's own statistics: of round rnd (zero if it sent no update) and of all applied rounds before."""
    d, K = cons["feature_dim"], len(cons["classes"])
    out = []
    for p in (f"own_round_{rnd}.npz", "own_cum.npz"):
        p = os.path.join(a.state, p)
        if os.path.exists(p):
            with np.load(p) as z:
                out.append((z["G"], z["C"]))
        else:
            out.append((np.zeros((d, d)), np.zeros((d, K))))
    return out


def _accept(a, cons, model, dG, dC, dvar, rnd):
    """Hold-out acceptance: the joint model of the round is kept only if, on the clinic's own labelled hold-out
    images, it is not worse than the model of the clinic's own data by more than the tolerance; otherwise only the
    clinic's own statistics of the round are added."""
    (Gr, Cr), (Gc, Cc) = _own(a, cons, rnd)
    Go, Co = Gc + Gr, Cc + Cr
    if np.trace(Go) < 0.5:
        print("hold-out check skipped: no own images yet")
        return dG, dC, dvar, "joint"
    X, y = _load_features(a.holdout, cons)
    F = feature_map(X)

    def acc(G, C, lam):
        known = np.nonzero(np.abs(C).sum(0) > 1e-9)[0]
        W = solve(G, C[:, known], lam)
        return float((known[np.argmax(F @ W, axis=1)] == y).mean())
    joint = dict(model, noise_var=model["noise_var"] + dvar)
    acc_j = acc(model["G"] + dG, model["C"] + dC, _lam_eff(joint, cons))
    acc_l = acc(Go, Co, cons["lam"])
    ok = acc_j >= acc_l - a.tolerance
    print(f"hold-out check: joint {acc_j:.4f}, own data {acc_l:.4f}, tolerance {a.tolerance} -> "
          + ("joint model kept" if ok else "joint model REJECTED (poisoning?): only this clinic's own statistics "
             "of the round are added"))
    with open(os.path.join(a.state, f"acceptance_round_{rnd}.json"), "w", encoding="utf-8") as fh:
        json.dump({"round": rnd, "holdout_acc_joint": acc_j, "holdout_acc_local": acc_l, "tolerance": a.tolerance,
                   "accepted": ok}, fh)
    return (dG, dC, dvar, "joint") if ok else (Gr, Cr, 0.0, "local")


def _weights(a, cons):
    model = _load_model(a, cons)
    if model["rounds"] == 0:
        raise SystemExit("the model is empty: run apply first")
    known = np.nonzero(np.abs(model["C"]).sum(0) > 1e-9)[0]     # classes seen so far
    W = solve(model["G"], model["C"][:, known], _lam_eff(model, cons))
    return W, known


def cmd_evaluate(a):
    cons = _cons(a)
    X, y = _load_features(a.features, cons)
    W, known = _weights(a, cons)
    pred = known[np.argmax(feature_map(X) @ W, axis=1)]
    acc = float((pred == y).mean())
    per = {cons["classes"][c]: float((pred[y == c] == c).mean()) for c in sorted(set(y.tolist()))}
    print(f"accuracy: {acc:.4f} on {len(y)} images ({len(known)} classes in the model)")
    for k, v in per.items():
        print(f"    {k:<30} {v:.3f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"accuracy": acc, "n": int(len(y)), "per_class": per}, f, indent=2,
                      ensure_ascii=False)
    return acc


def cmd_predict(a):
    from PIL import Image

    from apps.featurizer import Featurizer
    cons = _cons(a)
    W, known = _weights(a, cons)
    fz = Featurizer()
    with Image.open(a.image) as im:
        F = fz.features([fz.to_medmnist(im, cons["channels"], downscale=cons["downscale_to_28"]).copy()],
                        cons["channels"])
    s = (feature_map(F) @ W)[0]
    order = np.argsort(-s)
    print(f"Image: {os.path.basename(a.image)}")
    for r, k in enumerate(order[:3]):
        print(f"  {r + 1}. {cons['classes'][known[k]]:<30} score {s[k]:+.3f}")
    print("  (ridge-regression scores, not probabilities)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, state=False):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True, help="consortium directory (shared public files)")
        if state:
            p.add_argument("--state", required=True, help="private directory of the clinic")
        return p

    p = add("init")
    p.add_argument("--classes", nargs="+", required=True)
    p.add_argument("--dim", type=int, default=FEATURE_DIM, help="CLS size of the backbone (core/profile.py)")
    p.add_argument("--lam", type=float, default=1e-2)
    p.add_argument("--channels", type=int, choices=[1, 3], default=3)
    p.add_argument("--scheme", choices=["single", "threshold"], default="single",
                   help="single: clinics share one secret key; threshold: every clinic holds a share")
    p.add_argument("--parties", type=int, default=0, help="number of clinics (threshold mode)")
    p.add_argument("--threshold-t", type=int, default=0,
                   help="clinics needed to decrypt (default: all)")
    p.add_argument("--downscale28", action="store_true",
                   help="downscale images to 28x28 as in MedMNIST")
    p.add_argument("--no-pairmask", action="store_true",
                   help="threshold mode without pairwise masks (vulnerable to ciphertext cancellation; tests only)")
    p.add_argument("--pq", action="store_true",
                   help="hybrid X25519 + ML-KEM-768 sealing of key and decryption shares and a second mask layer")
    p.add_argument("--min-others", type=int, default=1,
                   help="threshold mode: a sum is decrypted only if, for every clinic v with images and every other "
                        "clinic j, the remaining clinics hold at least this many images (default 1)")
    add("keygen")
    p = add("keyshare", state=True)
    p.add_argument("--party", type=int, required=True, help="clinic index 0..N-1")
    p = add("pin", state=True)
    p.add_argument("--fingerprints", nargs="+", default=None,
                   help="fingerprints of the verification keys of clinics 0..N-1, obtained out of band")
    p.add_argument("--trust-dir", action="store_true", help="accept the shared folder as it is (simulation only)")
    p.add_argument("--mldsa-fingerprints", nargs="+", default=None,
                   help="--pq: ML-DSA fingerprints of clinics 0..N-1 (keyshare prints each clinic's own), out of band")
    add("combinekeys")
    add("tshare", state=True)
    add("tcombine", state=True)
    add("pqkey", state=True)
    add("pqpair", state=True)
    add("pqopen", state=True)
    p = add("decshare", state=True)
    p.add_argument("--updates", nargs="+", required=True, help="updates of this round")
    p.add_argument("--active", nargs="+", type=int, default=None,
                   help="clinics taking part in decryption (with --threshold-t)")
    p.add_argument("--out", required=True)
    p = add("reveal", state=True)
    p.add_argument("--updates", nargs="+", required=True, help="updates of this round")
    p.add_argument("--commits", nargs="+", required=True, help="share commitments of the decrypting set")
    p.add_argument("--out", required=True)
    p = add("features")
    p.add_argument("--images", required=True, help="folder with one sub-folder per class")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="at most N images per class")
    p.add_argument("--shard", default=None, help="i/n: take the i-th of n disjoint parts")
    p = add("encrypt", state=True)
    p.add_argument("--features")
    p.add_argument("--out", required=True)
    p.add_argument("--dp-eps", type=float, default=None)
    p.add_argument("--dp-delta", type=float, default=1e-5)
    p.add_argument("--empty", action="store_true",
                   help="no new images: send an encryption of zeros")
    p.add_argument("--peers", nargs="+", type=int, default=None,
                   help="clinics that submit updates in this round (pairwise masks; default all)")
    p.add_argument("--announcements", nargs="+", default=None,
                   help="the signed announcements of this round (announce) of all clinics that submit")
    p = add("announce", state=True)
    p.add_argument("--features")
    p.add_argument("--empty", action="store_true", help="no new images")
    p.add_argument("--out", required=True)
    p = add("aggregate")
    p.add_argument("--updates", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = add("apply", state=True)
    p.add_argument("--sum", help="aggregate from the server (single-key mode)")
    p.add_argument("--updates", nargs="+", help="updates of the round (threshold mode)")
    p.add_argument("--shares", nargs="+", help="decryption shares (threshold mode)")
    p.add_argument("--commits", nargs="+", help="share commitments (consortia with share commitments)")
    p.add_argument("--holdout", default=None,
                   help="labelled features of this clinic's own hold-out images: keep the joint model of the round "
                        "only if it is not worse on them than the model of the clinic's own data (poisoning)")
    p.add_argument("--tolerance", type=float, default=0.02)
    p = add("evaluate", state=True)
    p.add_argument("--features", required=True)
    p.add_argument("--json", default=None)
    p = add("predict", state=True)
    p.add_argument("--image", required=True)
    a = ap.parse_args()
    if a.cmd in ("encrypt", "announce") and not a.empty and not a.features:
        ap.error(f"{a.cmd}: --features or --empty is required")
    {"init": cmd_init, "keygen": cmd_keygen, "keyshare": cmd_keyshare_auth,
     "combinekeys": cmd_combinekeys, "pin": cmd_pin_auth, "tshare": cmd_tshare_auth, "tcombine": cmd_tcombine_auth,
     "pqkey": cmd_pqkey_auth, "pqpair": cmd_pqpair_auth, "pqopen": cmd_pqopen_auth,
     "decshare": cmd_decshare, "reveal": cmd_reveal, "features": cmd_features, "encrypt": cmd_encrypt,
     "aggregate": cmd_aggregate, "apply": cmd_apply, "announce": cmd_announce, "evaluate": cmd_evaluate,
     "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    main()
