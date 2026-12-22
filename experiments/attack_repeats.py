"""More runs of every attack on the clinic tool, before and after its fix (protocol: attack_repeats_protocol.json).

The attacks are those of the earlier protocols; their scripts are hashed there and stay unchanged. This file runs them
on new seeds against the current tool, or against the tool as it was before a fix (a git worktree, --tool-root):

    forgery   experiments/share_forgery.py: --attack adaptive | resign | crossset, --mode before | after
    guard     experiments/tool_guard_check.py: thin rounds, false image counts, poisoned rounds
    sum       experiments/sum_check_e2e.py: a clinic that doubles its C with shifted labels
    keysub    experiments/masked_tool_check.py: the server's own collective key against the tool before key checks
    keys      experiments/keyauth_tool_check.py: the same and other key forgeries against the current tool
    traffic   experiments/pq_hndl.py: recorded traffic and a later break of X25519, without and with ML-KEM

Four adaptations, none of which touches the tool:
  * images: identical images are removed from the pool first, so no clinic draws the same image twice (the tool skips
    repeated images, which would make the reference sums differ from the encrypted ones);
  * full-length fingerprints wherever an old script cut them to 64 bits;
  * the commit-reveal steps between decshare and apply, which the scripts older than that fix do not know;
  * against the current tool the adaptive attacker also signs a valid receipt (with_receipt).

    FCL_PROFILE=v2 python experiments/attack_repeats.py forgery --attack resign --mode after \
        --runs bloodmnist:2101:3:1 --out results/deep_prompts/attack_repeats_resign_after.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np

MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _paths(root):
    for p in (os.path.join(root, "tests"), os.path.join(root, "apps"), os.path.join(root, "experiments"), root):
        sys.path.insert(0, p)


def pool(flag):
    """(idx, F, y, K) of the stored training features without repeated images (the first of each is kept)."""
    z = np.load(os.path.join(MAIN, "data", "decrypt_model", f"{flag}_train_v2.npz"))
    F, seen, keep = z["F"], set(), []
    for i, r in enumerate(F):
        b = r.tobytes()
        if b not in seen:
            seen.add(b)
            keep.append(i)
    keep = np.asarray(keep)
    return z["idx"][keep], F[keep], z["y"][keep].astype(int).ravel(), int(z["y"].max()) + 1


def unique_split(TG):
    """tool_guard_check.split on the pool without repeated images (same parts and sizes)."""
    def split(flag, seed, N):
        idx, F, y, K = pool(flag)
        n_poison = 2 * (N * TG.N_R1 + (N - 1) * TG.N_R2)
        sizes = [(c, k, n) for c in range(N) for k, n in (("r1", TG.N_R1), ("r2", TG.N_R2), ("r3", TG.N_R3),
                                                          ("hold", TG.N_HOLD))]
        sizes += [(None, "test", TG.N_TEST), (None, "poison", n_poison)]
        pick = np.random.default_rng(seed).choice(len(idx), sum(n for *_, n in sizes), replace=False)
        parts, p = {}, 0
        for c, k, n in sizes:
            sl = pick[p:p + n]
            p += n
            parts[(c, k)] = (idx[sl], F[sl].astype(np.float64), y[sl])
        return parts, K
    return split


def load_forgery(tool_root):
    """share_forgery and tool_guard_check bound to the tool of tool_root."""
    _paths(MAIN)
    if tool_root != MAIN:
        _paths(tool_root)
    TG = importlib.import_module("tool_guard_check")
    assert os.path.samefile(TG.ROOT, tool_root), (TG.ROOT, tool_root)
    TG.split = unique_split(TG)
    sys.path.insert(0, os.path.join(MAIN, "experiments"))
    SF = importlib.import_module("share_forgery")
    SF.TOOL = tool_root
    return SF, TG


def with_receipt(SF):
    """The adaptive attack was written before the signed receipts. Against the current tool the attacker also signs a
    valid receipt of the real commitments, so that only the commitment check itself can stop its forged share."""
    plain = SF.attack

    def attack(fed, r, T, tmp, own_plain=None, mode="adaptive"):
        learned = plain(fed, r, T, tmp, own_plain=own_plain, mode=mode)
        if mode != "adaptive" or fed.mode != "after":
            return learned
        a = fed.N - 1
        path = os.path.join(fed.srv, f"share_{a}_r{r}.npz")
        blobs, meta = SF.hf.load_update(path)
        recs = [json.load(open(os.path.join(fed.srv, fed.commit_name(q, r)), encoding="utf-8")) for q in range(fed.N)]
        seen = [[q, recs[q]["share_sha256"]] for q in range(fed.N)]
        msg, ctx = os.path.join(tmp, "receipt.msg"), f"share-reveal|party={a}|round={r}"
        with open(msg, "wb") as fh:
            fh.write(json.dumps({"party": a, "round": r, "seen": seen, "sum_sha256": meta["sum_sha256"]},
                                sort_keys=True, separators=(",", ":")).encode())
        SF.mhe.run("sign", "-state", fed.st[a], "-in", msg, "-context", ctx, "-out", msg + ".sig")
        meta.update(seen=seen, seen_sig=open(msg + ".sig", "rb").read().hex())
        if fed.pq:
            SF.mhe.run_helper("sig", "sign", "-state", fed.st[a], "-in", msg, "-context", "mldsa|" + ctx,
                              "-out", msg + ".mldsa")
            meta["seen_mldsa"] = open(msg + ".mldsa", "rb").read().hex()
        SF.hf.save_update(path, blobs, meta)
        return learned
    SF.attack = attack


def current_federation(SF, TG):
    """tool_guard_check.Fed for the current tool: decshare commits, the first apply of a round reveals the shares."""
    class Fed(SF.Fed):
        def __init__(self, work, flag, parts, K, N, pq, port=None):
            super().__init__(work, flag, parts, K, N, pq, port, mode="after")

        def reveal_all(self, r):
            for q in range(self.N):
                if not os.path.exists(os.path.join(self.srv, f"share_{q}_r{r}.npz")):
                    good, out, _ = self.reveal(q, r)
                    if not good:
                        raise RuntimeError(f"reveal of clinic {q}, round {r}: {out[-500:]}")

        def apply(self, c, r, holdout=True, shs=None, commits=None):
            self.reveal_all(r)
            shs = [f"share_{q}_r{r}.npz" for q in range(self.N)]
            commits = [self.commit_name(q, r) for q in range(self.N)]
            if self.browser and c == 0:
                x = self.job("apply", updates=self.ups(r), shares=shs, commits=commits)
                return not x.get("error"), x.get("error") or "", x
            good, out, sec = TG.tool("apply", "--dir", self.srv, "--state", self.st[c], "--updates",
                                     *[os.path.join(self.srv, u) for u in self.ups(r)], "--shares",
                                     *[os.path.join(self.srv, s) for s in shs], "--commits",
                                     *[os.path.join(self.srv, f) for f in commits],
                                     *(["--holdout", self.ff(c, "hold")] if holdout else []))
            return good, out, {"s": sec}
    TG.Fed = Fed


def current_keyauth(KC, W, set_attr=setattr):
    """keyauth_tool_check with full-length fingerprints and commit -> reveal -> apply --commits."""
    from share_commit_shim import with_commitments
    raw, full = KC.tool, {}

    def record(*args):
        rc, out = raw(None, "", *args)
        if args[0] == "keyshare" and rc == 0:
            fp = re.search(r"(?<!ML-DSA )fingerprint ([0-9a-f]{64})", out).group(1)
            full[int(args[args.index("--party") + 1])] = fp
        return rc, out
    run = with_commitments(record)
    set_attr(KC, "tool", lambda times, key, *args: run(*args))
    setup = KC.setup_native

    def setup_native(*a, **k):
        fps, mfps = setup(*a, **k)
        return {i: full[i] for i in fps}, mfps
    set_attr(KC, "setup_native", setup_native)

    class Hub(W.Hub):
        def __init__(self, *a):
            super().__init__(*a)
            put = self.jobs.put

            def put_job(job):
                if job["kind"] == "apply":
                    shares = [os.path.join(self.srv, s) for s in job["shares"]]
                    commits = [f"commit_{i}_r1.json" for i in range(len(shares))]
                    shutil.copy(os.path.join(self.srv, commits[0]), shares[0] + ".commit.json")
                    for i in range(1, len(shares)):
                        shutil.copy(shares[i] + ".commit.json", os.path.join(self.srv, commits[i]))
                    put({"id": "reveal", "kind": "reveal", "updates": job["updates"], "commits": commits})
                    r = self.done.get(timeout=600)
                    assert not r.get("error"), r["error"]
                    run.release(shares)
                    job = dict(job, commits=commits)
                put(job)
            self.jobs.put = put_job
    set_attr(W, "Hub", Hub)


def distinct_seed(flag, seed, n):
    """keyauth_tool_check picks from the whole pool: the first of seed, seed + 10000, ... whose n images differ."""
    z = np.load(os.path.join(MAIN, "data", "decrypt_model", f"{flag}_train_v2.npz"))
    while True:
        pick = np.random.default_rng(seed).choice(len(z["idx"]), n, replace=False)
        if len({z["F"][i].tobytes() for i in pick}) == n:
            return seed
        seed += 10000


def key_substitution(MT, flag, seed, N):
    """The server's own collective key against the tool of MT.ROOT; what the server decrypts alone."""
    _, F, y, K = pool(flag)
    pick = np.random.default_rng(seed).choice(len(y), 150 * N, replace=False)
    work = tempfile.mkdtemp(prefix="keysub_")
    try:
        return MT.clinic_tool_substitution(work, F, y, np.split(pick, N), K, F.shape[1])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["forgery", "guard", "sum", "keysub", "keys", "traffic"])
    ap.add_argument("--runs", nargs="+", help="dataset:seed:clinics:pq[:t]")
    ap.add_argument("--seeds", nargs="+", type=int, help="traffic: seeds (every (N, t) of pq_hndl)")
    ap.add_argument("--attack", choices=["adaptive", "resign", "crossset"], default="adaptive")
    ap.add_argument("--mode", choices=["before", "after"], default="after")
    ap.add_argument("--tool-root", default=MAIN)
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("FCL_PROFILE") != "v2":
        raise SystemExit("run with FCL_PROFILE=v2")
    root = os.path.abspath(a.tool_root)

    if a.part == "traffic":
        _paths(MAIN)
        import pq_hndl as PQ
        PQ.run_grid(a.seeds, PQ.GRID, a.out)
        return
    if a.part == "forgery":
        SF, _ = load_forgery(root)
        with_receipt(SF)
    elif a.part in ("guard", "sum"):
        SF, TG = load_forgery(MAIN)
        current_federation(SF, TG)
        H = TG if a.part == "guard" else importlib.import_module("sum_check_e2e")
    elif a.part == "keysub":
        _paths(MAIN)
        import masked_tool_check as MT
        MT.ROOT = root
    else:
        _paths(MAIN)
        import keyauth_tool_check as KC
        import web_clinic as W
        current_keyauth(KC, W)

    res = json.load(open(a.out)) if os.path.exists(a.out) else {"part": a.part, "attack": a.attack, "mode": a.mode,
                                                                "tool_root": root, "runs": []}
    done = {r["spec"] for r in res["runs"]}
    for i, spec in enumerate(a.runs):
        if spec in done:
            continue
        flag, seed, n, pq, *tt = spec.split(":")
        seed, n, pq = int(seed), int(n), bool(int(pq))
        start, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
        port = (a.port + 4 * i) if a.browser else None
        if a.part == "forgery":
            r = SF.run(flag, seed, n, pq, a.mode, port=port, atk=a.attack, t=int(tt[0]) if tt else 0)
        elif a.part in ("guard", "sum"):
            r = H.run(flag, seed, n, pq, port=port)
        elif a.part == "keysub":
            r = key_substitution(MT, flag, seed, n)
        else:
            s = distinct_seed(flag, seed, KC.N_IMG * n) if not a.browser else seed
            r = KC.run_browser(flag, s, n, pq, port) if a.browser else KC.run_native(flag, s, n, pq)
            r["seed_used"] = s
        r = {k: v for k, v in r.items() if k not in ("browser_steps", "steps")}
        r.update(spec=spec, start=start, wall_s=round(time.time() - t0, 1), browser_run=a.browser)
        res["runs"].append(r)
        name = f"{a.part} {a.attack}" if a.part == "forgery" else a.part
        print(f"{start} {name} {a.mode} {spec}: {r['wall_s']} s", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
