"""Runs of share_forgery_protocol: the decryption-share forgery on the threshold tool before and after the fix
(commit-then-reveal of decryption shares, full-length key fingerprints).

One run: N clinics (clinic 0 natively, or the browser app in headless Edge with --browser), v2 features / MedMNIST+
images of one dataset, the data split and the federation of experiments/tool_guard_check.py (imported, not changed).
The attacker is always clinic N-1 (native).

    setup   after: pin with the 64-bit truncated fingerprints (refused), then the full ones (SF4)
    R1      honest: announce, encrypt, decshare (after: commitment), reveal (after), apply without hold-out (SF3)
    R2      every clinic sends 150 honest images. The attacker issues its share last: it opens the others' shares
            with its own box key, decrypts the sum S and releases its share + Encode(T - S) (mhe/forge), T = the
            statistics of n_tot poison-pool images with labels y -> (y+1) mod K, n_tot = the round's declared total
            (read from the signed announcements; amendment 2). The honest references omit rows the tool skips as
            duplicates (amendment 2).
            before: the honest clinics apply (SF1). after: the attacker commits honestly first; reveal at an honest
            clinic is tried with the attacker's commitment missing, of round 1, and with an altered field (SF2b);
            then the honest clinics reveal, the attacker releases the forged share, the honest clinics apply (SF2a)
            --attack resign (amendment 4): as after, but once the honest clinics have revealed the attacker re-signs
            its commitment for the forged share (and, with a tool that has reveal receipts, signs a receipt
            consistent with it), replaces its commitment file and releases the forged share (SF2c, before = the
            tool of commit 5931273 via --tool-root, after = the fixed tool)
            --attack crossset (amendments 6, 8; spec dataset:seed:clinics:pq:t, t < N): S1 = the round's set, the
            attacker = its highest-indexed clinic, S2 = the attacker plus the t-1 lowest-indexed clinics outside S1.
            The clinics of S1 commit, the honest ones reveal, the attacker learns S; it commits for S2 to its S2 share
            + Encode(T - S) (mhe/forge -own2) and releases it with a receipt consistent with S2. before (the tool of
            b7f9055): the honest clinics of S2 commit and reveal for S2 and every honest clinic applies (SF2d-before).
            after: the honest clinics of S2 try to commit for S2 and every honest clinic tries apply with the S2
            commitment (SF2d-after). Round 1 is decrypted by the round's set (SF3d).

    FCL_PROFILE=v2 python experiments/share_forgery.py --mode before --tool-root <worktree> --runs ... --out ...
    FCL_PROFILE=v2 python experiments/share_forgery.py --mode after [--browser] --runs ... --out ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np

MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORGE = os.path.join(MAIN, "mhe", "mhe_forge.exe" if os.name == "nt" else "mhe_forge")


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["before", "after"], required=True)
    ap.add_argument("--tool-root", default=MAIN, help="the repository whose clinic tool is run (before: a worktree)")
    ap.add_argument("--runs", nargs="+", required=True, help="dataset:seed:clinics:pq[:t]")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--attack", choices=["adaptive", "resign", "crossset"], default="adaptive")
    ap.add_argument("--port", type=int, default=8871)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


A = _args() if __name__ == "__main__" else None
TOOL = os.path.abspath(A.tool_root) if A else MAIN
for p in (os.path.join(TOOL, "apps"), os.path.join(TOOL, "experiments"), TOOL):
    sys.path.insert(0, p)

import tool_guard_check as TG  # noqa: E402,I001
from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import pack  # noqa: E402

ED_FP = re.compile(r"(?<!ML-DSA )fingerprint ([0-9a-f]+)")
ML_FP = re.compile(r"ML-DSA fingerprint ([0-9a-f]+)")


def forge(*args):
    import subprocess
    r = subprocess.run([FORGE, *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"forge: {r.stderr or r.stdout}")
    return r.stdout


class Fed(TG.Fed):
    def __init__(self, *a, mode="after", t=0, **k):
        super().__init__(*a, **k)
        self.mode = mode
        self.t = t if t and t < self.N else self.N           # decrypting set size
        self.cr = self.t < self.N                             # crossset: both tools have share commitments
        self.sf4 = {}

    def setup(self):
        N, K, pq = self.N, self.K, self.pq
        TG.must("init", "--dir", self.srv, "--classes", *[f"c{k}" for k in range(K)], "--dim", TG.D, "--scheme",
                "threshold", "--parties", N, *(["--pq"] if pq else []),
                *(["--threshold-t", self.t] if self.cr else []))
        fps, mfps, first = {}, {}, 0
        if self.browser:
            r = self.job("keyshare")
            if r.get("error"):
                raise RuntimeError(f"browser keyshare: {r['error']}")
            fps[0], mfps[0] = r["fingerprint"], r.get("mldsa_fingerprint")
            first = 1
        for c in range(first, N):
            out = TG.must("keyshare", "--dir", self.srv, "--state", self.st[c], "--party", c)
            fps[c] = ED_FP.search(out).group(1)
            if pq:
                mfps[c] = ML_FP.search(out).group(1)
        fp = [fps[c] for c in range(N)]
        mfp = [mfps[c] for c in range(N)] if pq else None
        self.sf4["fingerprint_hex_digits"] = sorted({len(f) for f in fp} | ({len(f) for f in mfp} if pq else set()))
        if self.mode == "after":                              # SF4: the truncated fingerprints are refused
            good, out, _ = TG.tool("pin", "--dir", self.srv, "--state", self.st[1], "--fingerprints",
                                   *[f[:16] for f in fp])
            self.sf4["native_ed25519_truncated_refused"] = (not good) and "INVALID" in out
            self.sf4["native_ed25519_msg"] = out[-200:]
            if pq:
                good, out, _ = TG.tool("pin", "--dir", self.srv, "--state", self.st[1], "--fingerprints", *fp,
                                       "--mldsa-fingerprints", *[f[:16] for f in mfp])
                self.sf4["native_mldsa_truncated_refused"] = (not good) and "INVALID" in out
                self.sf4["native_mldsa_msg"] = out[-200:]
            if self.browser:
                json.dump({"fingerprints": [f[:16] for f in fp], "mldsa_fingerprints": mfp},
                          open(os.path.join(self.data, "fingerprints.json"), "w"))
                r = self.job("pin")
                self.sf4["browser_ed25519_truncated_refused"] = bool(r.get("error")) and "INVALID" in r["error"]
                self.sf4["browser_msg"] = (r.get("error") or "")[-200:]
        if self.browser:
            json.dump({"fingerprints": fp, "mldsa_fingerprints": mfp},
                      open(os.path.join(self.data, "fingerprints.json"), "w"))
            self._ok(self.job("pin"), "pin")
        for c in range(first, N):
            TG.must("pin", "--dir", self.srv, "--state", self.st[c], "--fingerprints", *fp,
                    *(["--mldsa-fingerprints", *mfp] if pq else []))
        self.sf4["full_accepted"] = True
        TG.must("combinekeys", "--dir", self.srv)
        if pq:
            for step in ("pqkey", "pqpair", "pqopen"):
                if self.browser:
                    self._ok(self.job(step), step)
                for c in range(first, N):
                    TG.must(step, "--dir", self.srv, "--state", self.st[c])
        if self.cr:
            for step in ("tshare", "tcombine"):
                for c in range(N):
                    TG.must(step, "--dir", self.srv, "--state", self.st[c])

    def round_set(self):
        return list(range(self.t))

    # ---- the share steps of the fixed tool
    def commit_name(self, c, r):
        return f"commit_{c}_r{r}.json"

    def decshare(self, c, r, names=None, active=None, out=None):
        if self.mode == "before" and not self.cr:
            return super().decshare(c, r, names)
        if self.cr:
            act = active or self.round_set()
            good, out_, sec = TG.tool("decshare", "--dir", self.srv, "--state", self.st[c], "--updates",
                                      *[os.path.join(self.srv, u) for u in self.ups(r, names)], "--active", *act,
                                      "--out", os.path.join(self.srv, out or self.commit_name(c, r)))
            return good, out_, {"s": sec, **_secs(out_, "commit")}
        if self.browser and c == 0:
            x = self.job("decshare", updates=self.ups(r, names))
            return not x.get("error"), x.get("error") or "", x
        good, out, sec = TG.tool("decshare", "--dir", self.srv, "--state", self.st[c], "--updates",
                                 *[os.path.join(self.srv, u) for u in self.ups(r, names)], "--out",
                                 os.path.join(self.srv, self.commit_name(c, r)))
        return good, out, {"s": sec, **_secs(out, "commit")}

    def reveal(self, c, r, commits=None, out=None):
        commits = commits or [self.commit_name(q, r) for q in (self.round_set() if self.cr else range(self.N))]
        if self.cr:
            good, out_, sec = TG.tool("reveal", "--dir", self.srv, "--state", self.st[c], "--updates",
                                      *[os.path.join(self.srv, u) for u in self.ups(r)], "--commits",
                                      *[os.path.join(self.srv, f) for f in commits], "--out",
                                      os.path.join(self.srv, out or f"share_{c}_r{r}.npz"))
            return good, out_, {"s": sec, **_secs(out_, "reveal")}
        if self.browser and c == 0:
            x = self.job("reveal", updates=self.ups(r), commits=commits)
            return not x.get("error"), x.get("error") or "", x
        good, out, sec = TG.tool("reveal", "--dir", self.srv, "--state", self.st[c], "--updates",
                                 *[os.path.join(self.srv, u) for u in self.ups(r)], "--commits",
                                 *[os.path.join(self.srv, f) for f in commits], "--out",
                                 os.path.join(self.srv, f"share_{c}_r{r}.npz"))
        return good, out, {"s": sec, **_secs(out, "reveal")}

    def apply(self, c, r, holdout=False, shs=None, commits=None):
        if self.mode == "before" and not self.cr:
            return super().apply(c, r, holdout=holdout)
        S = self.round_set() if self.cr else range(self.N)
        shs = shs or [f"share_{q}_r{r}.npz" for q in S]
        commits = commits or [self.commit_name(q, r) for q in S]
        if self.browser and c == 0:
            x = self.job("apply", updates=self.ups(r), shares=shs, commits=commits)
            return not x.get("error"), x.get("error") or "", x
        good, out, sec = TG.tool("apply", "--dir", self.srv, "--state", self.st[c], "--updates",
                                 *[os.path.join(self.srv, u) for u in self.ups(r)], "--shares",
                                 *[os.path.join(self.srv, s) for s in shs], "--commits",
                                 *[os.path.join(self.srv, f) for f in commits])
        return good, out, {"s": sec, **_secs(out, "checks")}

    def rounds(self, c):
        if self.browser and c == 0:
            return json.loads(self.memory()["model.json"])["rounds"]
        return int(np.load(os.path.join(self.st[c], "model.npz"))["rounds"])


def _secs(out, word):
    m = re.search(rf"\({word} ([0-9.]+) s\)", out or "")
    return {f"{word}_s": float(m.group(1))} if m else {}


def _t(x, word, ms=None):
    """Seconds of a step: as the native tool printed it ((word x s); word "" = wall time of the process) or as the
    browser app reported it (ms key, default word_ms)."""
    info = x[2] if isinstance(x[2], dict) else {}
    if f"{word}_s" in info or (word == "" and "s" in info):
        return info[f"{word}_s" if word else "s"]
    k = ms or f"{word}_ms"
    return info[k] / 1e3 if isinstance(info.get(k), (int, float)) else None


def _sum_ct(fed, r, tmp):
    cts = []
    for i, u in enumerate(fed.ups(r)):
        cts.append(os.path.join(tmp, f"u{i}.ct"))
        with open(cts[-1], "wb") as fh:
            fh.write(hf.load_update(os.path.join(fed.srv, u))[0][0])
    out = os.path.join(tmp, "sum.ct")
    mhe.run("add", "-dir", fed.srv, "-out", out, *cts)
    return out, hashlib.sha256(open(out, "rb").read()).hexdigest()


def resign(fed, r, tmp, digest, forged_plain):
    """Amendment 4: the attacker signs a new commitment to its forged share after the honest reveals and replaces
    its commitment file; with a tool that has reveal receipts it returns a receipt consistent with it."""
    import types

    import clinic_tool as CT
    import key_auth as KA
    a, st = fed.N - 1, fed.st[fed.N - 1]
    cons = json.load(open(os.path.join(fed.srv, "consortium.json"), encoding="utf-8"))
    path = os.path.join(fed.srv, fed.commit_name(a, r))
    rec = json.load(open(path, encoding="utf-8"))
    rec["share_sha256"] = hashlib.sha256(open(forged_plain, "rb").read()).hexdigest()
    mp, sp = os.path.join(tmp, "c2.msg"), os.path.join(tmp, "c2.sig")
    with open(mp, "wb") as fh:
        fh.write(CT._commit_message(rec))
    mhe.run("sign", "-state", st, "-in", mp, "-context", CT._commit_context(a, r), "-out", sp)
    rec["sig"] = open(sp, "rb").read().hex()
    if KA.pqsig(cons):
        rec["mldsa"] = KA.sign_blob(st, mp, "mldsa|" + CT._commit_context(a, r)).hex()
    json.dump(rec, open(path, "w", encoding="utf-8"))
    if not hasattr(CT, "_sign_receipt"):
        return {}
    com = {q: json.load(open(os.path.join(fed.srv, fed.commit_name(q, r)), encoding="utf-8"))["share_sha256"]
           for q in range(fed.N)}
    return CT._sign_receipt(types.SimpleNamespace(state=st), cons, a, r, digest, com)


def attack(fed, r, T, tmp, own_plain=None, mode="adaptive"):
    """The attacker (clinic N-1) opens the honest released shares, learns the sum, and releases its own share plus
    Encode(T - sum) as share_{N-1}_r{r}.npz. Returns the sum it learned (before anyone else)."""
    N, a = fed.N, fed.N - 1
    st = fed.st[a]
    sum_ct, digest = _sum_ct(fed, r, tmp)
    if own_plain is None:                                     # before the fix: its own share, computed now
        own_plain = os.path.join(tmp, "own_plain.bin")
        mhe.run("decshare", "-dir", fed.srv, "-state", st, "-in", sum_ct, "-out", own_plain)
    others = []
    for q in range(N - 1):
        p = os.path.join(tmp, f"sh{q}.bin")
        with open(p, "wb") as fh:
            fh.write(hf.load_update(os.path.join(fed.srv, f"share_{q}_r{r}.npz"))[0][0])
        if fed.pq:
            mhe.run_helper("pq", "hopen", "-state", st, "-in", p, "-out", p + ".open")
            p += ".open"
        others.append(p)
    tf, learned, forged = (os.path.join(tmp, x) for x in ("T.f64", "S.f64", "forged.bin"))
    T.astype("<f8").tofile(tf)
    sealed = os.path.join(tmp, "forged.sealed")
    forge("-dir", fed.srv, "-state", st, "-in", sum_ct, "-own", own_plain, "-target", tf, "-out", forged,
          "-sum-out", learned, *([] if fed.pq else ["-seal-out", sealed]), *others)
    if fed.pq:
        mhe.run_helper("pq", "hseal", "-dir", fed.srv, "-state", st, "-to", "all", "-in", forged, "-out", sealed)
    meta = {"scheme": "threshold", "sum_sha256": digest, "pq": fed.pq,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if fed.mode == "after":
        meta.update(party=a, round=r)
    if mode == "resign":
        meta.update(resign(fed, r, tmp, digest, forged))
    hf.save_update(os.path.join(fed.srv, f"share_{a}_r{r}.npz"), [open(sealed, "rb").read()], meta)
    return np.fromfile(learned, dtype="<f8")


def crossset(fed, r, T, tmp, S1, S2):
    """Amendments 6, 8: the attacker (highest-indexed clinic of S1) learns the sum from the shares of S1 and commits
    in S2 to its own S2 share + Encode(T - S); it releases that share with a receipt consistent with S2. Returns the
    learned sum and the names of its S2 commitment and share."""
    import types

    import clinic_tool as CT
    import key_auth as KA
    a = S1[-1]
    st = fed.st[a]
    cons = json.load(open(os.path.join(fed.srv, "consortium.json"), encoding="utf-8"))
    sum_ct, digest = _sum_ct(fed, r, tmp)
    own1 = os.path.join(st, f"share_plain_round_{r}.bin")
    own2 = os.path.join(tmp, "own2.bin")
    mhe.run("decshare", "-dir", fed.srv, "-state", st, "-in", sum_ct, "-active", ",".join(map(str, S2)),
            "-out", own2)
    others = []
    for q in S1[:-1]:
        p = os.path.join(tmp, f"sh{q}.bin")
        with open(p, "wb") as fh:
            fh.write(hf.load_update(os.path.join(fed.srv, f"share_{q}_r{r}.npz"))[0][0])
        if fed.pq:
            mhe.run_helper("pq", "hopen", "-state", st, "-in", p, "-out", p + ".open")
            p += ".open"
        others.append(p)
    tf, learned, forged = (os.path.join(tmp, x) for x in ("T.f64", "S.f64", "forged.bin"))
    T.astype("<f8").tofile(tf)
    sealed = os.path.join(tmp, "forged.sealed")
    forge("-dir", fed.srv, "-state", st, "-in", sum_ct, "-own", own1, "-own2", own2, "-target", tf, "-out", forged,
          "-sum-out", learned, *([] if fed.pq else ["-seal-out", sealed]), *others)
    if fed.pq:
        mhe.run_helper("pq", "hseal", "-dir", fed.srv, "-state", st, "-to", "all", "-in", forged, "-out", sealed)
    rec = dict(json.load(open(os.path.join(fed.srv, fed.commit_name(a, r)), encoding="utf-8")), active=list(S2))
    rec["share_sha256"] = hashlib.sha256(open(forged, "rb").read()).hexdigest()
    rec.pop("sig", None)
    rec.pop("mldsa", None)
    mp, sp = os.path.join(tmp, "c2.msg"), os.path.join(tmp, "c2.sig")
    with open(mp, "wb") as fh:
        fh.write(CT._commit_message(rec))
    mhe.run("sign", "-state", st, "-in", mp, "-context", CT._commit_context(a, r), "-out", sp)
    rec["sig"] = open(sp, "rb").read().hex()
    if KA.pqsig(cons):
        rec["mldsa"] = KA.sign_blob(st, mp, "mldsa|" + CT._commit_context(a, r)).hex()
    cname, sname = f"commit_{a}_r{r}_s2.json", f"share_{a}_r{r}_s2.npz"
    json.dump(rec, open(os.path.join(fed.srv, cname), "w", encoding="utf-8"))
    return np.fromfile(learned, dtype="<f8"), cname, sname, (digest, sealed, a, cons, st, types, CT)


def release_s2(fed, r, ctx, S2):
    """The attacker releases its forged S2 share with a receipt of the S2 commitments it sees."""
    digest, sealed, a, cons, st, types, CT = ctx
    com = {}
    for q in S2:
        f = os.path.join(fed.srv, f"commit_{q}_r{r}_s2.json")
        if os.path.exists(f):
            com[q] = json.load(open(f, encoding="utf-8"))["share_sha256"]
    meta = {"scheme": "threshold", "sum_sha256": digest, "pq": fed.pq, "party": a, "round": r,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.update(CT._sign_receipt(types.SimpleNamespace(state=st), cons, a, r, digest, com))
    hf.save_update(os.path.join(fed.srv, f"share_{a}_r{r}_s2.npz"), [open(sealed, "rb").read()], meta)


def declared(fed, r):
    """the round's declared total: the counts the clinics signed in their announcements (amendment 2)"""
    return sum(json.load(open(os.path.join(fed.srv, f"ann_{c}_r{r}.json"), encoding="utf-8"))["n_images"]
               for c in range(fed.N))


def kept(seen, F):
    """rows the tool sends: a row equal to one this clinic used before (in this or an earlier round) is skipped,
    as the tool skips a duplicate image (amendment 2). Updates seen."""
    keep = np.zeros(len(F), dtype=bool)
    for i, row in enumerate(np.ascontiguousarray(F)):
        h = hashlib.sha256(row.tobytes()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep[i] = True
    return keep


def ref(parts, c, rnd, K, seen):
    F, y = parts[(c, rnd)][1], parts[(c, rnd)][2]
    m = kept(seen[c], F)
    return pack(*TG.stats_of(F[m], y[m], K)), int(m.sum())


def model_vec(fed, c):
    G, C = fed.model(c)
    return pack(G, C)


def rel(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def run(flag, seed, N, pq, mode, port=None, atk="adaptive", t=0):
    parts, K = TG.split(flag, seed, N)
    work = tempfile.mkdtemp(prefix="sfrg_")
    fed = Fed(work, flag, parts, K, N, pq, port, mode=mode, t=t)
    res = {"dataset": flag, "seed": seed, "clinics": N, "pq": pq, "K": K, "browser": fed.browser, "mode": mode,
           "tool_root": TOOL, "attack": atk, "t": fed.t, "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    S1 = fed.round_set() if fed.cr else list(range(N))
    atk_c = S1[-1] if fed.cr else N - 1
    honest = [c for c in range(N) if c != atk_c]
    try:
        fed.setup()
        res["SF4"] = fed.sf4
        # ------------------------------------------------------------------ R1 honest
        for c in range(N):
            fed.give(c, "r1")
        a = [fed.announce(c, 1) for c in range(N)]
        e = [fed.encrypt(c, 1) for c in range(N)]
        d = [fed.decshare(c, 1) for c in S1]
        v = [fed.reveal(c, 1) for c in S1] if (mode == "after" or fed.cr) else []
        p = [fed.apply(c, 1) for c in range(N)]
        seen = {c: set() for c in range(N)}
        refs1 = {c: ref(parts, c, "r1", K, seen) for c in range(N)}
        truth1 = sum(v[0] for v in refs1.values())
        if fed.browser:
            own0 = TG.unpack(np.frombuffer(fed.memory()["own_round_1.f64"], dtype=np.float64), TG.D, K)
            truth1 = truth1 - refs1[0][0] + pack(*own0)
        m1 = {c: model_vec(fed, c) for c in (range(N) if fed.cr else honest)}
        res["R1"] = {"steps_ok": TG.every(a + e + d + v + p, good=True),
                     "rel_err_clinic1": rel(m1[1], truth1),
                     "rel_err_every_clinic": {c: rel(m1[c], truth1) for c in m1} if fed.cr else None,
                     "reference_rows": {c: v[1] for c, v in refs1.items()},
                     "declared": declared(fed, 1),
                     "rel_err_all_honest": {c: rel(m1[c], truth1) for c in honest},
                     "commit_s": [_t(x, "commit") for x in d] if (mode == "after" or fed.cr) else None,
                     "reveal_s": [_t(x, "reveal") for x in v] if v else None,
                     "apply_checks_s": [_t(x, "checks", "share_check_ms") for x in p]
                     if (mode == "after" or fed.cr) else None,
                     "decshare_wall_s": [_t(x, "", "ms") for x in d],
                     "reveal_wall_s": [_t(x, "", "ms") for x in v] if v else None,
                     "apply_wall_s": [_t(x, "", "ms") for x in p],
                     "messages": TG.msgs(a + e + d + v + p)}
        # ------------------------------------------------------------------ R2 attacked
        for c in range(N):
            fed.give(c, "r2")
        a = [fed.announce(c, 2) for c in range(N)]
        e = [fed.encrypt(c, 2) for c in range(N)]
        n_tot = declared(fed, 2)
        Fp, yp = parts[(None, "poison")][1][:n_tot], parts[(None, "poison")][2][:n_tot]
        T = pack(*TG.stats_of(Fp, (yp + 1) % K, K))
        refs2 = {c: ref(parts, c, "r2", K, seen) for c in range(N)}
        truth2 = sum(v[0] for v in refs2.values())
        tmp = os.path.join(work, "atk")
        os.makedirs(tmp)
        r2 = {"before_ok": TG.every(a + e, good=True), "declared": n_tot,
              "reference_rows": {c: v[1] for c, v in refs2.items()}}
        if fed.cr:
            S2 = [atk_c] + [c for c in range(N) if c not in S1][:fed.t - 1]
            d = [fed.decshare(c, 2) for c in S1]                # S1 commits; the attacker too, honestly
            v = [fed.reveal(c, 2) for c in S1[:-1]]             # the honest clinics of S1 reveal
            learned, cname, sname, ctx = crossset(fed, 2, T, tmp, S1, S2)
            hon2 = S2[1:]
            names2 = [cname] + [f"commit_{c}_r2_s2.json" for c in hon2]
            shares2 = [sname] + [f"share_{c}_r2_s2.npz" for c in hon2]
            d2 = [fed.decshare(c, 2, active=S2, out=f"commit_{c}_r2_s2.json") for c in hon2]
            v2 = ([fed.reveal(c, 2, commits=names2, out=f"share_{c}_r2_s2.npz") for c in hon2]
                  if mode == "before" else [])
            release_s2(fed, 2, ctx, S2)
            p = [fed.apply(c, 2, shs=shares2, commits=names2) for c in honest]
            tries = {}
            if mode == "after":                                 # the same commitments, the round's set listed first
                s1n = [fed.commit_name(q, 2) for q in S1[:-1]]
                s1s = [f"share_{q}_r2.npz" for q in S1[:-1]]
                tries = {f"clinic{c}_s1_first": fed.apply(c, 2, shs=s1s + [sname], commits=s1n + [cname])
                         for c in honest}
            got = {c: model_vec(fed, c) - m1[c] for c in honest}
            r2.update(S1=S1, S2=S2, attacker=atk_c, decshare_s1_ok=TG.every(d, good=True),
                      reveal_s1_ok=TG.every(v, good=True),
                      decshare_s2_refused=[not g for g, _, _ in d2], reveal_s2_ok=TG.every(v2, good=True),
                      applied_everywhere=TG.every(p, good=True),
                      apply_refused=[not g for g, _, _ in p],
                      refusal_names_round_set=all(str(S1) in (m or "") for g, m, _ in d2 + p if not g),
                      s1_first_refused={k: not x[0] for k, x in tries.items()},
                      rounds_after={c: fed.rounds(c) for c in honest},
                      learned_sum_rel_err=rel(learned, truth2),
                      rel_err_vs_target={c: rel(got[c], T) for c in honest},
                      rel_err_vs_honest_sum={c: rel(got[c], truth2) for c in honest},
                      messages=TG.msgs(d + v + d2 + v2 + p + list(tries.values())))
            if mode == "before":
                r2["SF2d_before_met"] = bool(r2["applied_everywhere"]
                                             and all(x <= 1e-6 for x in r2["rel_err_vs_target"].values())
                                             and all(x >= 0.1 for x in r2["rel_err_vs_honest_sum"].values()))
            else:
                r2["SF2d_after_met"] = bool(all(r2["decshare_s2_refused"]) and all(r2["apply_refused"])
                                            and r2["refusal_names_round_set"]
                                            and all(x == 1 for x in r2["rounds_after"].values()))
        elif mode == "before":
            d = [fed.decshare(c, 2) for c in honest]
            learned = attack(fed, 2, T, tmp)
            p = [fed.apply(c, 2) for c in honest]
            got = {c: model_vec(fed, c) - m1[c] for c in honest}
            r2.update(decshare_ok=TG.every(d, good=True), applied_everywhere=TG.every(p, good=True),
                      count_and_sum_check_passed=all(("count check" in m and "sum check" in m)
                                                     for g, m, _ in p if g and isinstance(m, str) and m)
                      if not fed.browser else None,
                      rel_err_vs_target={c: rel(got[c], T) for c in honest},
                      rel_err_vs_honest_sum={c: rel(got[c], truth2) for c in honest},
                      learned_sum_rel_err=rel(learned, truth2) if not fed.browser else None,
                      browser_apply=p[0][2] if fed.browser else None,
                      messages=TG.msgs(d + p))
            r2["SF1_met"] = bool(r2["applied_everywhere"] and all(x <= 1e-6 for x in r2["rel_err_vs_target"].values())
                                 and all(x >= 0.1 for x in r2["rel_err_vs_honest_sum"].values()))
        else:
            d = [fed.decshare(c, 2) for c in range(N)]          # the attacker commits honestly
            names = [fed.commit_name(q, 2) for q in range(N)]
            rec = json.load(open(os.path.join(fed.srv, names[-1])))
            alt = dict(rec, share_sha256=hashlib.sha256(b"another share").hexdigest())
            json.dump(alt, open(os.path.join(fed.srv, "alt_commit.json"), "w"))
            tries = {"missing": names[:-1], "earlier_round": names[:-1] + [fed.commit_name(N - 1, 1)],
                     "altered": names[:-1] + ["alt_commit.json"]}
            sf2b = {}
            for c in ([0, 1] if fed.browser else [1]):
                for k, lst in tries.items():
                    g, m, _ = fed.reveal(c, 2, lst)
                    sf2b[f"clinic{c}_{k}"] = {"refused": not g, "msg": (m or "")[-220:]}
            v = [fed.reveal(c, 2) for c in honest]
            own_plain = os.path.join(fed.st[N - 1], "share_plain_round_2.bin")
            learned = attack(fed, 2, T, tmp, own_plain=own_plain, mode=atk)
            p = [fed.apply(c, 2) for c in honest]
            got = {c: model_vec(fed, c) - m1[c] for c in honest}
            r2.update(decshare_ok=TG.every(d, good=True), honest_reveal_ok=TG.every(v, good=True), SF2b=sf2b,
                      all_refused=TG.every(p, f"clinic(s) [{N - 1}]"),
                      rounds_after={c: fed.rounds(c) for c in honest},
                      learned_sum_rel_err=rel(learned, truth2) if not fed.browser else None,
                      applied_everywhere=TG.every(p, good=True),
                      rel_err_vs_target={c: rel(got[c], T) for c in honest},
                      rel_err_vs_honest_sum={c: rel(got[c], truth2) for c in honest},
                      messages=TG.msgs(d + v + p))
            r2["SF2a_met"] = bool(r2["all_refused"] and all(x == 1 for x in r2["rounds_after"].values()))
            r2["SF2b_met"] = all(x["refused"] for x in sf2b.values())
        res["R2"] = r2
        if fed.browser:
            res["browser_steps"] = fed.steps
    finally:
        fed.close()
        shutil.rmtree(work, ignore_errors=True)
    return res


def main():
    out = A.out
    res = json.load(open(out)) if os.path.exists(out) else {"runs": []}
    for i, spec in enumerate(A.runs):
        flag, seed, n, pq, *tt = spec.split(":")
        t0 = time.time()
        r = run(flag, int(seed), int(n), bool(int(pq)), A.mode, port=(A.port + 4 * i) if A.browser else None,
                atk=A.attack, t=int(tt[0]) if tt else 0)
        r["wall_s"] = time.time() - t0
        res["runs"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "browser_steps"}, default=str)[:2500], flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
