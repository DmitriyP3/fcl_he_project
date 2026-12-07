#!/usr/bin/env python3
"""Authentication of the consortium's key material for threshold consortia of apps/clinic_tool.py and
apps/clinic_masked.py (clinic_masked runs every step itself; with clinic_tool the clinic runs them by hand).

Why. The collective public key that clinics encrypt under (mhe_cpk.bin) lies in the folder the server controls, and
mhe does not sign the clinics' public key shares (mhe_ckg_i.bin). A server that puts the public key of its own secret
there decrypts the sum of a round alone (pairwise masks hide single updates, not the sum). The consortium
description (consortium.json, mhe_params.json) lies there too: a server that sets "pq" or "pairmask" to false
silently switches off the ML-KEM layer or the masks. And every key of the folder is bound to its clinic by Ed25519
only, which an attacker able to forge Ed25519 while the protocol runs (a quantum computer) defeats.

What. After keyshare a clinic signs its key share with its pinned Ed25519 key and records in its private state the
hashes of consortium.json, mhe_params.json and of its own key share. Before it encrypts or issues a decryption share
it verifies every clinic's key share and box key against the pinned keys, recombines the collective public key from
the verified shares itself and compares it with the folder's; every verified file is recorded by hash, and a file
that changes afterwards is refused. With hybrid signatures (consortium flag "pqsig") every clinic also holds an
ML-DSA-65 key (FIPS 204; mhe/sig), pinned by fingerprint like the Ed25519 key, and its key share, box key, signing
key, ML-KEM key and ML-KEM pair secrets carry an ML-DSA signature as well; a file is accepted only if both verify.

    python apps/key_auth.py after-keyshare --dir cons --state sA      # every clinic, right after keyshare
    python apps/key_auth.py pin   --dir cons --state sA --fingerprints g0 g1 g2   # pqsig: ML-DSA fingerprints
    python apps/key_auth.py attest --dir cons --state sA --files mhe_pq_0.pub     # pqsig: after pqkey / pqpair
    python apps/key_auth.py check --dir cons --state sA [--pq] [--no-cpk]          # before encrypt / decshare
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import mhe  # noqa: E402

PIN = "consortium_pin.json"
VERIFIED = "verified_keys.json"


def sha_file(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pqsig(cons):
    return bool(cons.get("pqsig"))


def sig(*args):
    if not mhe.helper("sig"):
        raise SystemExit("hybrid signatures: build the ML-DSA helper with  python scripts/build_helpers.py")
    return mhe.run_helper("sig", *args)


def party(state):
    p = os.path.join(state, "party.txt")
    if not os.path.exists(p):
        raise SystemExit(f"no clinic index in {state}: run keyshare first")
    return int(open(p).read().strip())


def file_context(q, name):
    return f"file|party={q}|name={name}"


def check_description(d, state):
    """Refuse a consortium description that changed after this clinic's keyshare (no record: nothing to check)."""
    pin = os.path.join(state, PIN)
    if not os.path.exists(pin):
        return False
    rec = json.load(open(pin))
    for name in ("consortium.json", "mhe_params.json"):
        if sha_file(os.path.join(d, name)) != rec[name]:
            raise SystemExit(f"INVALID {name}: it changed after this clinic ran keyshare (a server could switch off "
                             "the ML-KEM layer or the pairwise masks this way); this clinic stops")
    return True


def after_keyshare(d, state, cons):
    """Sign the own key share (Ed25519), create and use the ML-DSA key (pqsig), record the description's hashes."""
    own = party(state)
    ckg = f"mhe_ckg_{own}.bin"
    if os.path.exists(os.path.join(state, PIN)):
        raise SystemExit(f"{state} already holds a key-authentication record")
    mhe.run("sign", "-state", state, "-in", os.path.join(d, ckg), "-context", f"ckg|party={own}",
            "-out", os.path.join(d, f"mhe_ckg_{own}.sig"))
    out = ""
    if pqsig(cons):
        out = sig("keygen", "-dir", d, "-state", state, "-party", own)
        attest(d, state, cons, [ckg, f"mhe_box_{own}.pub", f"mhe_sig_{own}.pub"])
    with open(os.path.join(state, PIN), "w") as f:
        json.dump({"consortium.json": sha_file(os.path.join(d, "consortium.json")),
                   "mhe_params.json": sha_file(os.path.join(d, "mhe_params.json")),
                   "own_ckg_sha256": sha_file(os.path.join(d, ckg)), "pqsig": pqsig(cons)}, f, indent=1)
    return out


def pin(d, state, fingerprints=None, trust_dir=False):
    if fingerprints:
        return sig("pin", "-dir", d, "-state", state, "-fingerprints", ",".join(fingerprints))
    if trust_dir:
        return sig("pin", "-dir", d, "-state", state, "-trust-dir")
    raise SystemExit("hybrid signatures: pin needs the ML-DSA fingerprints of all clinics (obtained outside the "
                     "server's channel; keyshare prints each clinic's own)")


def attest(d, state, cons, names):
    """ML-DSA signature of this clinic's published files (pqsig only)."""
    if not pqsig(cons):
        return
    own = party(state)
    for name in names:
        sig("sign", "-state", state, "-in", os.path.join(d, name), "-context", file_context(own, name),
            "-out", os.path.join(d, name + ".mldsa"))


def verify_file(d, state, cons, q, name, ed_sig=None, ed_context=None):
    path = os.path.join(d, name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {name} of clinic {q}")
    try:
        if ed_sig:
            mhe.run("verify", "-dir", d, "-state", state, "-party", q, "-in", path, "-context", ed_context,
                    "-sig", os.path.join(d, ed_sig))
        if pqsig(cons):
            sig("verify", "-dir", d, "-state", state, "-party", q, "-in", path, "-context", file_context(q, name),
                "-sig", path + ".mldsa")
    except RuntimeError as e:
        raise SystemExit(f"INVALID {name}: not signed by clinic {q} ({str(e).strip()}); this clinic stops") from e


def check(d, state, cons, pq=False, cpk=True, pairs=False):
    """Verify the key material before use; returns False (and checks nothing) for a state without a record."""
    if not check_description(d, state):
        print("note: this clinic's state has no key-authentication record (keyshare with an older tool): the "
              "collective key and the consortium description are not checked")
        return False
    rec_pin = json.load(open(os.path.join(state, PIN)))
    if rec_pin["pqsig"] != pqsig(cons):
        raise SystemExit("INVALID consortium description: hybrid signatures were switched; this clinic stops")
    own, n = party(state), cons["parties"]
    recf = os.path.join(state, VERIFIED)
    rec = json.load(open(recf)) if os.path.exists(recf) else {}
    todo = []
    for q in range(n):
        todo.append((q, f"mhe_box_{q}.pub", f"mhe_box_{q}.sig", f"box|party={q}"))
        if cpk:
            todo.append((q, f"mhe_ckg_{q}.bin", f"mhe_ckg_{q}.sig", f"ckg|party={q}"))
        if pq:
            todo.append((q, f"mhe_pq_{q}.pub", None, None))       # its Ed25519 signature is checked by mhe/pq
        if pairs and q != own and pqsig(cons) and os.path.exists(os.path.join(d, f"mhe_pqpair_{q}_to_{own}.bin")):
            todo.append((q, f"mhe_pqpair_{q}_to_{own}.bin", None, None))   # one end of each pair writes it
    changed = False
    for q, name, ed_sig, ed_ctx in todo:
        h = sha_file(os.path.join(d, name))
        if name in rec:
            if rec[name] != h:
                raise SystemExit(f"INVALID {name}: it changed after this clinic verified it; this clinic stops")
            continue
        verify_file(d, state, cons, q, name, ed_sig, ed_ctx)
        if name == f"mhe_ckg_{own}.bin" and h != rec_pin["own_ckg_sha256"]:
            raise SystemExit(f"INVALID {name}: not the key share this clinic generated; this clinic stops")
        rec[name], changed = h, True
    if cpk:
        h = sha_file(os.path.join(d, "mhe_cpk.bin"))
        if "mhe_cpk.bin" in rec:
            if rec["mhe_cpk.bin"] != h:
                raise SystemExit("INVALID collective public key: it changed after this clinic verified it; nothing "
                                 "is encrypted")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copy(os.path.join(d, "mhe_params.json"), tmp)
                for q in range(n):
                    shutil.copy(os.path.join(d, f"mhe_ckg_{q}.bin"), tmp)
                mhe.run("combinekeys", "-dir", tmp)
                if h is None or sha_file(os.path.join(tmp, "mhe_cpk.bin")) != h:
                    raise SystemExit("INVALID collective public key: it is not the combination of the clinics' "
                                     "signed key shares (substituted in the shared folder?); nothing is encrypted")
            rec["mhe_cpk.bin"], changed = h, True
    if changed:
        with open(recf, "w") as fh:
            json.dump(rec, fh, indent=1)
    return True


def sign_blob(state, path, context):
    """ML-DSA signature of a file, as bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "s.mldsa")
        sig("sign", "-state", state, "-in", path, "-context", context, "-out", out)
        return open(out, "rb").read()


def verify_blob(d, state, q, path, context, signature):
    """Verify an ML-DSA signature given as bytes (state None: the server, keys of the folder)."""
    with tempfile.TemporaryDirectory() as tmp:
        sp = os.path.join(tmp, "s.mldsa")
        with open(sp, "wb") as fh:
            fh.write(signature)
        sig("verify", "-dir", d, *(["-state", state] if state else []), "-party", q, "-in", path,
            "-context", context, "-sig", sp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("after-keyshare", "pin", "attest", "check"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True)
        p.add_argument("--state", required=True)
        if name == "pin":
            p.add_argument("--fingerprints", nargs="+")
            p.add_argument("--trust-dir", action="store_true")
        if name == "attest":
            p.add_argument("--files", nargs="+", required=True)
        if name == "check":
            p.add_argument("--pq", action="store_true")
            p.add_argument("--no-cpk", action="store_true")
            p.add_argument("--pairs", action="store_true")
    a = ap.parse_args()
    cons = json.load(open(os.path.join(a.dir, "consortium.json"), encoding="utf-8"))
    if a.cmd == "after-keyshare":
        print(after_keyshare(a.dir, a.state, cons) or "key share signed; consortium description recorded")
    elif a.cmd == "pin":
        print(pin(a.dir, a.state, a.fingerprints, a.trust_dir))
    elif a.cmd == "attest":
        attest(a.dir, a.state, cons, a.files)
    elif check(a.dir, a.state, cons, pq=a.pq, cpk=not a.no_cpk, pairs=a.pairs):
        print("key material of all clinics verified")


if __name__ == "__main__":
    main()
