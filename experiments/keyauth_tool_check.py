"""Confirmation of masked_tool amendment 1: key authentication in apps/clinic_tool.py and the browser clinic app.

native   one honest round through the changed clinic_tool (N clinics of 150 images, v2 features), then on copies of
         the consortium: (a) the server's own collective key, (b) a key share replaced and the key recombined,
         (c) consortium.json changed, (d) a state without the key-authentication record; with --pq (e) a box key
         re-signed with a clinic's Ed25519 key (an Ed25519 forger), (f) an update without / with a wrong ML-DSA
         signature. Cost: key check (first and later), ML-DSA per update, update size.
browser  clinic 0 in headless Edge (apps/web_clinic/app.html), clinics 1..N-1 clinic_tool.py, one honest round
         (keyshare, pin with the printed fingerprints, [ML-KEM], encrypt, decshare, apply), then the page's refusals:
         substituted collective key, changed consortium.json, jobs outside its protocol, [forged Ed25519 box key at
         pqpair]; secrets searched in everything the aggregator received.

    python scripts/build_mhe.py; python scripts/build_pq.py; python scripts/build_helpers.py
    python scripts/build_web.py; python scripts/build_web_app.py
    FCL_PROFILE=v2 python experiments/keyauth_tool_check.py --part native --runs organcmnist:721:3:0 ...
    FCL_PROFILE=v2 python experiments/keyauth_tool_check.py --part browser --runs organcmnist:731:3:0 ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "apps"))

import key_auth as KA  # noqa: E402,I001

from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, pack  # noqa: E402

OUT = os.path.join(ROOT, "results", "deep_prompts")
N_IMG = 150
D = 384


def tool(times, key, *args):
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", "clinic_tool.py"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if times is not None:
        times[key] = times.get(key, 0.0) + time.perf_counter() - t0
    return r.returncode, r.stdout + r.stderr


def ok(times, key, *args):
    rc, out = tool(times, key, *args)
    if rc != 0:
        raise RuntimeError(f"clinic_tool {args[0]} failed: {out[-2000:]}")
    return out


def evil_keys(work, cons):
    """A one-party 'consortium' with the same parameters: its secret is the server's."""
    evil = os.path.join(work, "evil")
    os.makedirs(evil)
    pj = json.load(open(os.path.join(cons, "mhe_params.json")))
    pj["parties"], pj["threshold"] = 1, 1
    json.dump(pj, open(os.path.join(evil, "mhe_params.json"), "w"))
    mhe.run("keyshare", "-dir", evil, "-state", os.path.join(work, "evil_state"), "-party", 0)
    mhe.run("signkey", "-dir", evil, "-state", os.path.join(work, "evil_state"), "-party", 0)
    mhe.run("combinekeys", "-dir", evil)
    return evil


def stats_vec(F, y, K):
    return pack(*client_stats(feature_map(F), y, K))


def setup_native(times, cons, states, N, K, pq, first=0):
    """keyshare / pin / combinekeys / pq steps for clinics first..N-1 (clinic_tool); returns the fingerprints."""
    fps, mfps = {}, {}
    for i in range(first, N):
        out = ok(times, "keyshare", "keyshare", "--dir", cons, "--state", states[i], "--party", i)
        fps[i] = re.search(r"fingerprint ([0-9a-f]{16})", out).group(1)
        if pq:
            mfps[i] = re.search(r"ML-DSA fingerprint ([0-9a-f]+)", out).group(1)
    return fps, mfps


def refused_all(times, cons, states, args_of, expect):
    """Every clinic's command refused with a message containing `expect`; returns (count, messages)."""
    n, msgs = 0, []
    for i, st in enumerate(states):
        rc, out = tool(times, "attacks", *args_of(i, st))
        good = rc != 0 and expect in out
        n += good
        if not good:
            msgs.append(out[-300:])
    return n, msgs


# ----------------------------------------------------------------------------------------------- native
def run_native(flag, seed, N, pq):
    z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
    K = int(z["y"].max()) + 1
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(z["idx"]), N_IMG * N, replace=False)
    F, y = z["F"][pick], z["y"][pick].astype(int).ravel()
    work = tempfile.mkdtemp(prefix="keyauth_")
    times = {}
    res = {"dataset": flag, "seed": seed, "clinics": N, "pq": pq, "K": K}
    try:
        cons = os.path.join(work, "cons")
        st = [os.path.join(work, f"s{i}") for i in range(N)]
        ok(times, "setup", "init", "--dir", cons, "--classes", *[f"c{k}" for k in range(K)], "--dim", D,
           "--scheme", "threshold", "--parties", N, *(["--pq"] if pq else []))
        fps, mfps = setup_native(times, cons, st, N, K, pq)
        for i in range(N):
            ok(times, "pin", "pin", "--dir", cons, "--state", st[i], "--fingerprints", *[fps[q] for q in range(N)],
               *(["--mldsa-fingerprints", *[mfps[q] for q in range(N)]] if pq else []))
        ok(times, "setup", "combinekeys", "--dir", cons)
        if pq:
            for step in ("pqkey", "pqpair", "pqopen"):
                for i in range(N):
                    ok(times, step, step, "--dir", cons, "--state", st[i])
        # cost of the key check alone, on a copy of clinic 0's state: first (verifies and recombines) and later
        cst = os.path.join(work, "check_state")
        shutil.copytree(st[0], cst)
        c = json.load(open(os.path.join(cons, "consortium.json")))
        t0 = time.perf_counter()
        KA.check(cons, cst, c, pq=pq)
        res["key_check_first_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        KA.check(cons, cst, c, pq=pq)
        res["key_check_later_s"] = time.perf_counter() - t0
        # the honest round
        vs, ups = [], []
        for i in range(N):
            sl = slice(i * N_IMG, (i + 1) * N_IMG)
            f = os.path.join(work, f"f{i}.npz")
            np.savez(f, X=F[sl], y=y[sl])
            vs.append(stats_vec(F[sl], y[sl], K))
            ups.append(os.path.join(work, f"u{i}.npz"))
            ok(times, "encrypt", "encrypt", "--dir", cons, "--state", st[i], "--features", f, "--out", ups[-1])
        ok(times, "server", "aggregate", "--dir", cons, "--updates", *ups, "--out", os.path.join(work, "sum.npz"))
        shares = [os.path.join(work, f"sh{i}.npz") for i in range(N)]
        for i in range(N):
            ok(times, "decshare", "decshare", "--dir", cons, "--state", st[i], "--updates", *ups, "--out", shares[i])
        for i in range(N):
            ok(times, "apply", "apply", "--dir", cons, "--state", st[i], "--updates", *ups, "--shares", *shares)
        G = sum(client_stats(feature_map(F[i * N_IMG:(i + 1) * N_IMG]), y[i * N_IMG:(i + 1) * N_IMG], K)[0]
                for i in range(N))
        C = sum(client_stats(feature_map(F[i * N_IMG:(i + 1) * N_IMG]), y[i * N_IMG:(i + 1) * N_IMG], K)[1]
                for i in range(N))
        models = [np.load(os.path.join(s, "model.npz")) for s in st]
        res["honest"] = {
            "max_rel_err": max(max(np.abs(m["G"] - G).max() / np.abs(G).max(),
                                   np.abs(m["C"] - C).max() / np.abs(C).max()) for m in models),
            "clinics_identical": all(np.array_equal(m["G"], models[0]["G"]) and np.array_equal(m["C"], models[0]["C"])
                                     for m in models)}
        meta = hf.load_update(ups[0])[1]
        res["update_bytes"] = os.path.getsize(ups[0])
        res["mldsa_meta_bytes"] = len(meta.get("mldsa", "")) + (len('"mldsa": ""') if pq else 0)
        if pq:
            t0 = time.perf_counter()
            for _ in range(3):
                KA.sign_blob(st[0], ups[0], "timing")
            res["mldsa_sign_s"] = (time.perf_counter() - t0) / 3
        res["update_mldsa_signed"] = bool(meta.get("mldsa")) == pq
        # ---------------------------------------------------------- attacks, each on a fresh copy
        def copy(tag):
            d = os.path.join(work, tag)
            shutil.copytree(cons, os.path.join(d, "cons"))
            ss = []
            for i in range(N):
                shutil.copytree(st[i], os.path.join(d, f"s{i}"))
                ss.append(os.path.join(d, f"s{i}"))
            return os.path.join(d, "cons"), ss, d

        evil = evil_keys(work, cons)

        def enc_args(cc, d):
            return lambda i, s: ("encrypt", "--dir", cc, "--state", s, "--empty", "--out", os.path.join(d, f"x{i}.npz"))

        def written(d):
            return sum(os.path.exists(os.path.join(d, f"x{i}.npz")) for i in range(N))

        # (a) the server's own collective key
        cc, ss, d = copy("a")
        shutil.copy(os.path.join(evil, "mhe_cpk.bin"), os.path.join(cc, "mhe_cpk.bin"))
        n, m = refused_all(times, cc, ss, enc_args(cc, d), "INVALID collective public key")
        res["a_substituted_cpk"] = {"refused": n, "updates_written": written(d), "msgs": m}
        # (b) a key share replaced, the collective key recombined: clinics that verified it before / a clinic that
        # did not (its record of verified files removed)
        cc, ss, d = copy("b")
        shutil.copy(os.path.join(evil, "mhe_ckg_0.bin"), os.path.join(cc, f"mhe_ckg_{N - 1}.bin"))
        mhe.run("combinekeys", "-dir", cc)
        n1, m1 = refused_all(times, cc, ss, enc_args(cc, d), "changed after this clinic verified it")
        for s in ss:
            os.remove(os.path.join(s, KA.VERIFIED))
        n2, m2 = refused_all(times, cc, ss, enc_args(cc, d), f"INVALID mhe_ckg_{N - 1}.bin")
        res["b_substituted_share"] = {"refused_verified_before": n1, "refused_fresh": n2, "updates_written": written(d),
                                      "msgs": m1 + m2}
        # (c) consortium.json changed after keyshare
        cc, ss, d = copy("c")
        cj = json.load(open(os.path.join(cc, "consortium.json"), encoding="utf-8"))
        cj["pq" if pq else "pairmask"] = False
        json.dump(cj, open(os.path.join(cc, "consortium.json"), "w", encoding="utf-8"))
        n, m = refused_all(times, cc, ss, enc_args(cc, d), "INVALID consortium.json")
        res["c_description"] = {"refused": n, "updates_written": written(d), "msgs": m}
        # (d) a state without the record
        cc, ss, d = copy("d")
        for s in ss:
            os.remove(os.path.join(s, KA.PIN))
        n, m = refused_all(times, cc, ss, enc_args(cc, d), "no key-authentication record")
        res["d_no_record"] = {"refused": n, "updates_written": written(d), "msgs": m}
        if pq:
            # (e) clinic 1's box key replaced by the server's, re-signed with clinic 1's Ed25519 key
            cc, ss, d = copy("e")
            shutil.copy(os.path.join(evil, "mhe_box_0.pub"), os.path.join(cc, "mhe_box_1.pub"))
            mhe.run("sign", "-state", ss[1], "-in", os.path.join(cc, "mhe_box_1.pub"), "-context", "box|party=1",
                    "-out", os.path.join(cc, "mhe_box_1.sig"))
            ed_ok = "valid" in mhe.run("verify", "-dir", cc, "-state", ss[0], "-party", 1, "-in",
                                       os.path.join(cc, "mhe_box_1.pub"), "-context", "box|party=1",
                                       "-sig", os.path.join(cc, "mhe_box_1.sig"))
            others = [s for i, s in enumerate(ss) if i != 1]
            for s in others:
                os.remove(os.path.join(s, KA.VERIFIED))
            n, m = 0, []
            for s in others:
                rc, out = tool(times, "attacks", "encrypt", "--dir", cc, "--state", s, "--empty", "--out",
                               os.path.join(d, "x.npz"))
                good = rc != 0 and "INVALID mhe_box_1.pub" in out and "ML-DSA" in out
                n += good
                m += [] if good else [out[-300:]]
            res["e_forged_ed25519"] = {"ed25519_accepts": ed_ok, "refused": n, "clinics": len(others),
                                       "updates_written": int(os.path.exists(os.path.join(d, "x.npz"))), "msgs": m}
            # (f) round 2: clinic 1's update without its ML-DSA signature / with clinic 0's
            cc, ss, d = copy("f")
            u2 = [os.path.join(d, f"r2u{i}.npz") for i in range(N)]
            for i in range(N):
                ok(times, "attacks", "encrypt", "--dir", cc, "--state", ss[i], "--empty", "--out", u2[i])
            bl, m1 = hf.load_update(u2[1])
            m0 = hf.load_update(u2[0])[1]
            out_f = {}
            for tag, val in (("missing", None), ("wrong", m0["mldsa"])):
                mm = dict(m1)
                if val is None:
                    del mm["mldsa"]
                else:
                    mm["mldsa"] = val
                bad = os.path.join(d, f"bad_{tag}.npz")
                hf.save_update(bad, bl, mm)
                upd = [u2[0], bad, *u2[2:]]
                rc, out = tool(times, "attacks", "aggregate", "--dir", cc, "--updates", *upd, "--out",
                               os.path.join(d, "s.npz"))
                srv = rc != 0 and "ML-DSA" in out
                n, mm_ = refused_all(times, cc, ss, lambda i, s, upd=upd: (
                    "decshare", "--dir", cc, "--state", s, "--updates", *upd, "--out", os.path.join(d, f"sh{i}.npz")),
                    "ML-DSA")
                out_f[tag] = {"server_refused": srv, "clinics_refused": n, "msgs": mm_}
            out_f["shares_written"] = sum(os.path.exists(os.path.join(d, f"sh{i}.npz")) for i in range(N))
            res["f_update_mldsa"] = out_f
        res["times_s"] = times
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


# ----------------------------------------------------------------------------------------------- browser
def run_browser(flag, seed, N, pq, port):
    import web_clinic as W
    work = tempfile.mkdtemp(prefix="keyauth_web_")
    res = {"dataset": flag, "seed": seed, "clinics": N, "pq": pq, "steps": [], "native_s": {}}
    try:
        data = os.path.join(work, "data")
        man = W.make_data(flag, N, seed, data)
        K = man["K"]
        hub = W.Hub(data, work)
        page_origin = f"http://127.0.0.1:{port}"
        s1 = ThreadingHTTPServer(("127.0.0.1", port), W.static_handler(hub))
        G = W.aggregator_handler(hub, page_origin)
        hub.inject = []

        class Agg(G):                # the aggregator of web_clinic, able to list names of the attacker's choice
            def send(self, code, body=b"", ctype="application/json"):
                if hub.inject and code == 200 and self.path.startswith("/api/list"):
                    body = json.dumps(json.loads(body) + hub.inject).encode()
                return super().send(code, body, ctype)
        s2 = ThreadingHTTPServer(("127.0.0.1", port + 1), Agg)
        for s in (s1, s2):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        SRV = hub.srv
        st = [None] + [os.path.join(work, f"s{i}") for i in range(1, N)]
        jid = [0]

        def browser(kind, expect_ok=True, **kw):
            jid[0] += 1
            before = {n: os.stat(os.path.join(SRV, n)).st_mtime_ns for n in os.listdir(SRV)}
            hub.jobs.put({"id": jid[0], "kind": kind, **kw})
            r = hub.done.get(timeout=1800)
            # files the job added to or changed in the server's folder (every upload goes there)
            r["new_server_files"] = sorted(n for n in os.listdir(SRV)
                                           if before.get(n) != os.stat(os.path.join(SRV, n)).st_mtime_ns)
            res["steps"].append({k: r.get(k) for k in ("kind", "ms", "refused", "error", "check_ms", "features_ms",
                                                       "crypto_ms", "images", "new_server_files")})
            if expect_ok and r.get("error"):
                raise RuntimeError(f"browser {kind} failed: {r['error']} {r.get('log')}")
            return r

        edge = subprocess.Popen([W.EDGE, "--headless=new", f"--user-data-dir={os.path.join(work, 'edge')}",
                                 "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                                 "--disable-background-timer-throttling",
                                 f"{page_origin}/app.html?party=0&agg=http://127.0.0.1:{port + 1}&test=1"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            res["browser"] = hub.hello.get(timeout=300)
            nt = res["native_s"]
            ok(nt, "setup", "init", "--dir", SRV, "--classes", *[f"c{k}" for k in range(K)], "--dim", D,
               "--scheme", "threshold", "--parties", N, *(["--pq"] if pq else []))
            r0 = browser("keyshare")
            fps, mfps = setup_native(nt, SRV, st, N, K, pq, first=1)
            fps[0], mfps[0] = r0["fingerprint"], r0.get("mldsa_fingerprint")
            fp = [fps[q] for q in range(N)]
            mfp = [mfps[q] for q in range(N)] if pq else None
            # the fingerprints reach the browser clinic from its own staff (a file on its own disk here), not
            # through the job channel
            json.dump({"fingerprints": fp, "mldsa_fingerprints": mfp},
                      open(os.path.join(data, "fingerprints.json"), "w"))
            browser("pin")
            for i in range(1, N):
                ok(nt, "pin", "pin", "--dir", SRV, "--state", st[i], "--fingerprints", *fp,
                   *(["--mldsa-fingerprints", *mfp] if pq else []))
            ok(nt, "setup", "combinekeys", "--dir", SRV)
            if pq:
                browser("pqkey")
                for i in range(1, N):
                    ok(nt, "pqkey", "pqkey", "--dir", SRV, "--state", st[i])
                # (W2, pq) a forged box key of clinic 1, re-signed with its Ed25519 key, before the browser's
                # first check: refused by ML-DSA; then the genuine key back
                evil = evil_keys(work, SRV)
                gen = {n: open(os.path.join(SRV, n), "rb").read() for n in ("mhe_box_1.pub", "mhe_box_1.sig")}
                shutil.copy(os.path.join(evil, "mhe_box_0.pub"), os.path.join(SRV, "mhe_box_1.pub"))
                mhe.run("sign", "-state", st[1], "-in", os.path.join(SRV, "mhe_box_1.pub"), "-context", "box|party=1",
                        "-out", os.path.join(SRV, "mhe_box_1.sig"))
                rf = browser("pqpair", expect_ok=False)
                res["W2_forged_ed25519"] = {"refused": bool(rf.get("refused")) and "ML-DSA" in (rf.get("error") or ""),
                                            "error": rf.get("error"), "published": rf["new_server_files"]}
                for n, b in gen.items():
                    open(os.path.join(SRV, n), "wb").write(b)
                browser("pqpair")
                for i in range(1, N):
                    ok(nt, "pqpair", "pqpair", "--dir", SRV, "--state", st[i])
                browser("pqopen")
                for i in range(1, N):
                    ok(nt, "pqopen", "pqopen", "--dir", SRV, "--state", st[i])
            # (W2) the server's own collective key before the browser's first check of it: refused, nothing published
            ev = os.path.join(work, "evil") if pq else evil_keys(work, SRV)
            good_cpk = open(os.path.join(SRV, "mhe_cpk.bin"), "rb").read()
            shutil.copy(os.path.join(ev, "mhe_cpk.bin"), os.path.join(SRV, "mhe_cpk.bin"))
            r = browser("encrypt", expect_ok=False)
            w2_first = {"refused": bool(r.get("refused")) and "not the combination" in (r.get("error") or ""),
                        "error": r.get("error"), "published": r["new_server_files"]}
            open(os.path.join(SRV, "mhe_cpk.bin"), "wb").write(good_cpk)
            # the honest round
            re0 = browser("encrypt", threads=0)
            ups = [f"upd_0_r{re0['round']}.npz"]
            vs = [None]
            for i in range(1, N):
                ref = np.load(os.path.join(data, f"ref_clinic{i}.npz"))
                f = os.path.join(work, f"f{i}.npz")
                np.savez(f, X=ref["F"], y=ref["y"])
                vs.append(stats_vec(ref["F"], ref["y"].astype(int), K))
                ok(nt, "encrypt", "encrypt", "--dir", SRV, "--state", st[i], "--features", f, "--out",
                   os.path.join(SRV, f"upd_{i}_r1.npz"))
                ups.append(f"upd_{i}_r1.npz")
            ok(nt, "server", "aggregate", "--dir", SRV, "--updates", *[os.path.join(SRV, u) for u in ups],
               "--out", os.path.join(work, "sum.npz"))
            browser("decshare", updates=ups)
            for i in range(1, N):
                ok(nt, "decshare", "decshare", "--dir", SRV, "--state", st[i], "--updates",
                   *[os.path.join(SRV, u) for u in ups], "--out", os.path.join(SRV, f"share_{i}_r1.npz"))
            shs = [f"share_{i}_r1.npz" for i in range(N)]
            browser("apply", updates=ups, shares=shs)
            for i in range(1, N):
                ok(nt, "apply", "apply", "--dir", SRV, "--state", st[i], "--updates",
                   *[os.path.join(SRV, u) for u in ups], "--shares", *[os.path.join(SRV, s) for s in shs])
            round_ms = sum(s["ms"] for s in res["steps"][-3:])
            res["round_browser_s"] = round_ms / 1000
            res["encrypt"] = {k: re0.get(k) for k in ("check_ms", "features_ms", "crypto_ms", "images", "update_bytes")}
            browser("memory")       # ?test=1: the tab's files to the page's own origin, for the checks below
            state_files = [p for p, _ in json.load(open(os.path.join(hub.dbg, "memory.json")))["state"]]
            # ---------------------------------------------------------- the page's refusals (W2)
            w2 = {"substituted_cpk_first": w2_first}
            shutil.copy(os.path.join(ev, "mhe_cpk.bin"), os.path.join(SRV, "mhe_cpk.bin"))
            r = browser("encrypt", expect_ok=False)
            w2["substituted_cpk"] = {"refused": bool(r.get("refused"))
                                     and "collective public key" in (r.get("error") or ""),
                                     "error": r.get("error"), "published": r["new_server_files"]}
            open(os.path.join(SRV, "mhe_cpk.bin"), "wb").write(good_cpk)
            raw = open(os.path.join(SRV, "consortium.json"), "rb").read()
            cj = json.loads(raw)
            cj["pq" if pq else "pairmask"] = False
            json.dump(cj, open(os.path.join(SRV, "consortium.json"), "w"))
            r = browser("encrypt", expect_ok=False)
            w2["description"] = {"refused": bool(r.get("refused")) and "consortium.json" in (r.get("error") or ""),
                                 "error": r.get("error"), "published": r["new_server_files"]}
            open(os.path.join(SRV, "consortium.json"), "wb").write(raw)
            r1 = browser("run", expect_ok=False, bin="mhe", args=["decshare", "-dir", "/srv", "-state", "/state",
                                                                  "-in", "/srv/upd_1_r1.npz", "-out", "/srv/x.bin"])
            r2 = browser("cp", expect_ok=False, **{"from": "/state/mhe_sk.bin", "to": "/srv/leak.bin"})
            w2["outside_protocol"] = {"refused": all(bool(x.get("refused")) and "not a step" in (x.get("error") or "")
                                                     for x in (r1, r2)),
                                      "published": r1["new_server_files"] + r2["new_server_files"]}
            # descriptive: names that leave the server's folder, listed by the aggregator, are never fetched
            hub.inject = [{"name": "../state/mhe_pins.json", "size": 2, "mtime": 1},
                          {"name": "..", "size": 2, "mtime": 1}, {"name": "/state/x", "size": 2, "mtime": 1}]
            r3 = browser("decshare", expect_ok=False, updates=[])
            hub.inject = []
            w2["traversal_names_ignored"] = sorted(r3.get("ignored_names") or [])
            res["W2"] = w2
        finally:
            try:
                hub.jobs.put({"kind": "quit"})
                time.sleep(0.5)
            finally:
                edge.kill()
                s1.shutdown()
                s2.shutdown()
                hub.received.close()
        # ---------------------------------------------------------- checks
        dbg = hub.dbg
        nf = D * (D + 1) // 2 + D * K
        v0 = np.fromfile(os.path.join(dbg, "__p__v.f64"), "<f8")[:nf]
        ref0 = np.load(os.path.join(data, "ref_clinic0.npz"))
        v0py = stats_vec(ref0["F"], ref0["y"].astype(int), K)
        res["browser_stats_vs_python_rel"] = float(np.abs(v0 - v0py).max() / np.abs(v0py).max())
        total = v0 + np.sum(vs[1:], axis=0)
        got = np.fromfile(os.path.join(dbg, "__p__sum.f64"), "<f8")[:nf]
        res["browser_decrypt_rel_err"] = float(np.abs(got - total).max() / np.abs(total).max())
        m1 = np.load(os.path.join(st[1], "model.npz"))
        nat = pack(m1["G"], m1["C"])
        res["native_decrypt_rel_err"] = float(np.abs(nat - total).max() / np.abs(total).max())
        res["browser_vs_native_rel"] = float(np.abs(nat - got).max() / np.abs(total).max())
        with open(os.path.join(work, "aggregator_received.bin"), "rb") as f:
            blob = f.read()
        for n in os.listdir(SRV):
            with open(os.path.join(SRV, n), "rb") as f:
                blob += b"\0" + f.read()
        probes = {}
        for p in state_files:
            name = os.path.basename(p)
            b = open(os.path.join(dbg, "__state__" + name), "rb").read()
            if name.endswith((".json", ".txt")) or name.startswith("upd_r"):
                continue        # public: pins, records, party index, the clinic's own (published) update
            if name == "mhe_sig.key":
                b = b[:32]      # Ed25519 private key = seed || public key; the public half is published
            probes[name] = [b] if len(b) <= 128 else [b[o:o + 64] for o in (len(b) // 4, len(b) // 2, 3 * len(b) // 4)]
        vb = v0.astype("<f8").tobytes()
        probes["plaintext_sums"] = [vb[o:o + 64] for o in (0, len(vb) // 2, len(vb) - 64)]
        res["leak_found"] = {k: any(w in blob for w in ws) for k, ws in probes.items()}
        u = open(os.path.join(dbg, "__p__u.ct"), "rb").read()
        res["control_found"] = all(u[o:o + 64] in blob for o in (len(u) // 4, len(u) // 2, 3 * len(u) // 4))
        res["aggregator_served_code"] = any(p.endswith((".js", ".mjs", ".wasm", ".html", ".onnx"))
                                            for p in hub.agg_paths)
        res["download_mb"] = (sum(os.path.getsize(os.path.join(W.BUILD, n)) for n in os.listdir(W.BUILD)
                                  if n != "pq.wasm" or pq) / 1e6
                              + sum(os.path.getsize(os.path.join(W.APP, n)) for n in ("app.html", "clinic_app.js",
                                                                                      "memfs.js")) / 1e6)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["native", "browser"], required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="dataset:seed:clinics:pq(0/1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8811)
    a = ap.parse_args()
    allr = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for k, spec in enumerate(a.runs):
        flag, seed, n, pq = spec.split(":")
        seed, n, pq = int(seed), int(n), bool(int(pq))
        t0 = time.perf_counter()
        r = run_native(flag, seed, n, pq) if a.part == "native" else run_browser(flag, seed, n, pq, a.port + 2 * k)
        r["wall_s"] = time.perf_counter() - t0
        allr[f"{a.part}|{spec}"] = r
        json.dump(allr, open(a.out, "w"), indent=1)
        print(f"{a.part} {spec}: {time.perf_counter() - t0:.0f} s", json.dumps(
            {k2: v for k2, v in r.items() if k2 not in ("steps", "times_s", "native_s", "browser")})[:1500], flush=True)


if __name__ == "__main__":
    main()
