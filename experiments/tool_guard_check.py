"""Confirmation of tool_guard_protocol: checks against a participant in apps/clinic_tool.py and the browser clinic
app, the browser clinic's persistence and backup, the measurement harness restricted to loopback.

One run: N clinics (clinic 0 natively, or in headless Edge with --browser), v2 features / MedMNIST+ images of one
dataset; per clinic 150 images in round 1, 150 in round 2, 60 in round 3 and 100 hold-out images; 300 test images.

    R1  honest, with announce and --holdout (S0); natively also, on a copy, every clinic with --dp-eps 1 (S0dp);
        browser: the browser is closed after encrypt and started again on the same profile; after R1 a backup, a
        fresh profile, a restore with a wrong password, then with the right one
    R2  thin: only clinic 1 has new images; announce, encrypt with the announcements (S1a); then poisoned: clinic N-1
        sends the statistics of 2 x (honest images in the model after the round) images with labels y -> (y+1) mod K,
        declared honestly, the others 150 new images each, apply --holdout (S4)
    R3  clinics 0 and 1 have 60 new images, the others none; encrypt without announcements, decshare (S1b, a thin
        sum); the server raises the declared count of clinic 0's update (S3); clinic N-1 re-signs its empty update
        declaring 60 images (S2): decshare, apply; then R4 encrypt and decshare at the honest clinics (blocked)
    harness (browser runs): index.html with an aggregator on a non-loopback address; names with ../ listed to the app

    FCL_PROFILE=v2 python experiments/tool_guard_check.py --runs organsmnist:741:3:0 ... --out results/....json
    FCL_PROFILE=v2 python experiments/tool_guard_check.py --browser --runs organsmnist:751:3:0 ... --out ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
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

import clinic_tool as CT  # noqa: E402,I001
import key_auth as KA  # noqa: E402

from core import he_files as hf  # noqa: E402
from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, pack, solve, unpack  # noqa: E402

N_R1, N_R2, N_R3, N_HOLD, N_TEST = 150, 150, 60, 100, 300
D = 384
LAM = 1e-2


def tool(*args):
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", "clinic_tool.py"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode == 0, r.stdout + r.stderr, time.perf_counter() - t0


def must(*args):
    good, out, _ = tool(*args)
    if not good:
        raise RuntimeError(f"clinic_tool {args[0]} failed: {out[-2000:]}")
    return out


# ----------------------------------------------------------------------------------------------- data
def split(flag, seed, N):
    z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
    K = int(z["y"].max()) + 1
    n_poison = 2 * (N * N_R1 + (N - 1) * N_R2)
    sizes = [(c, k, n) for c in range(N) for k, n in (("r1", N_R1), ("r2", N_R2), ("r3", N_R3), ("hold", N_HOLD))]
    sizes += [(None, "test", N_TEST), (None, "poison", n_poison)]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(z["idx"]), sum(n for *_, n in sizes), replace=False)
    parts, p = {}, 0
    for c, k, n in sizes:
        sl = pick[p:p + n]
        p += n
        parts[(c, k)] = (z["idx"][sl], z["F"][sl].astype(np.float64), z["y"][sl].astype(int).ravel())
    return parts, K


def stats_of(F, y, K):
    return client_stats(feature_map(F), y, K)


def accuracy(G, C, lam, F, y):
    known = np.nonzero(np.abs(C).sum(0) > 1e-9)[0]
    W = solve(G, C[:, known], lam)
    return float((known[np.argmax(feature_map(F) @ W, axis=1)] == y).mean())


def write_images(flag, idx, folder):
    import medmnist_images as MI
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    order = np.argsort(idx)
    ims = np.zeros((len(idx), 224, 224, 3), np.uint8)
    for pos, chunk in MI.stream224(flag, "train", idx[order], chunk=128):
        ims[pos] = chunk if chunk.ndim == 4 else chunk[..., None]
    names = [None] * len(idx)
    for j, o in enumerate(order):
        im = ims[j]
        gray = (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all()
        names[o] = f"img_{idx[o]:06d}.png"
        Image.fromarray(im[..., 0] if gray else im).save(os.path.join(folder, names[o]))
    return names


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


# ----------------------------------------------------------------------------------------------- the federation
class Fed:
    """N clinics; clinic 0 is clinic_tool or the browser app. Server files live in self.srv."""

    def __init__(self, work, flag, parts, K, N, pq, port=None):
        self.work, self.flag, self.parts, self.K, self.N, self.pq, self.port = work, flag, parts, K, N, pq, port
        self.browser = port is not None
        self.st = [os.path.join(work, f"s{c}") for c in range(N)]
        self.feat = os.path.join(work, "feat")
        os.makedirs(self.feat)
        self.src = {}           # clinic -> features file or None (no new images), natives
        self.steps = []
        if self.browser:
            self._servers()
        else:
            self.srv = os.path.join(work, "cons")
        for c in range(N):
            np.savez(self.ff(c, "hold"), X=parts[(c, "hold")][1], y=parts[(c, "hold")][2])

    def ff(self, c, k):
        return os.path.join(self.feat, f"{k}_{c}.npz")

    # ---- browser plumbing
    def _servers(self):
        import web_clinic as W
        self.W = W
        self.data = os.path.join(self.work, "data")
        os.makedirs(self.data)
        self.hub = hub = W.Hub(self.data, self.work)
        self.page = f"http://127.0.0.1:{self.port}"
        s1 = ThreadingHTTPServer(("127.0.0.1", self.port), W.static_handler(hub))
        hub.inject = []
        G = W.aggregator_handler(hub, self.page)

        class Agg(G):
            def send(self, code, body=b"", ctype="application/json"):
                if hub.inject and code == 200 and self.path.startswith("/api/list"):
                    body = json.dumps(json.loads(body) + hub.inject).encode()
                return super().send(code, body, ctype)
        s2 = ThreadingHTTPServer(("127.0.0.1", self.port + 1), Agg)
        self.servers = [s1, s2]
        for s in self.servers:
            threading.Thread(target=s.serve_forever, daemon=True).start()
        self.srv = hub.srv
        self.jid = 0
        self.man = {"flag": self.flag, "K": self.K, "clinics": {"clinic0": []}, "holdout": {"clinic0": []}}
        self.imgs = {}
        for k in ("r1", "r2", "r3", "hold"):
            folder = os.path.join(self.data, "clinic0_holdout" if k == "hold" else "clinic0")
            names = write_images(self.flag, self.parts[(0, k)][0], folder)
            self.imgs[k] = [{"file": n, "label": int(lab)} for n, lab in zip(names, self.parts[(0, k)][2])]
        self.man["holdout"]["clinic0"] = self.imgs["hold"]
        self._man()
        self.edge = None
        self.profile = os.path.join(self.work, "edge1")
        self.start_edge()

    def _man(self):
        json.dump(self.man, open(os.path.join(self.data, "manifest.json"), "w"))

    def start_edge(self, profile=None):
        self.profile = profile or self.profile
        self.edge = subprocess.Popen([self.W.EDGE, "--headless=new", f"--user-data-dir={self.profile}",
                                      "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                                      "--disable-background-timer-throttling",
                                      f"{self.page}/app.html?party=0&agg=http://127.0.0.1:{self.port + 1}&test=1"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return self.hub.hello.get(timeout=300)

    def stop_edge(self):
        self.hub.jobs.put({"id": 0, "kind": "quit"})
        time.sleep(3)              # the page leaves its loop; IndexedDB has been written after the last step
        self.edge.terminate()
        self.edge.wait(timeout=60)
        time.sleep(2)

    def job(self, kind, **kw):
        self.jid += 1
        before = {n: os.stat(os.path.join(self.srv, n)).st_mtime_ns for n in os.listdir(self.srv)}
        self.hub.jobs.put({"id": self.jid, "kind": kind, **kw})
        r = self.hub.done.get(timeout=1800)
        r["new_server_files"] = sorted(n for n in os.listdir(self.srv)
                                       if before.get(n) != os.stat(os.path.join(self.srv, n)).st_mtime_ns)
        self.steps.append({k: r.get(k) for k in ("kind", "ms", "refused", "error", "check_ms", "features_ms",
                                                  "key_check_ms", "announcement_check_ms", "images_ms", "sign_ms",
                                                  "count_check_ms", "holdout_check_ms", "holdout_features_ms",
                                                  "accepted", "images", "new_server_files", "ignored_names")})
        return r

    def memory(self):
        """The browser's /state as {name: bytes} (?test=1: copied to the page's own origin)."""
        for f in os.listdir(self.hub.dbg):
            if f.startswith("__state__") or f.startswith("__p__"):
                os.remove(os.path.join(self.hub.dbg, f))
        self.job("memory")
        return {f[len("__state__"):]: open(os.path.join(self.hub.dbg, f), "rb").read()
                for f in os.listdir(self.hub.dbg) if f.startswith("__state__")}

    # ---- setup
    def setup(self):
        N, K, pq = self.N, self.K, self.pq
        must("init", "--dir", self.srv, "--classes", *[f"c{k}" for k in range(K)], "--dim", D, "--scheme",
             "threshold", "--parties", N, *(["--pq"] if pq else []))
        fps, mfps = {}, {}
        first = 0
        if self.browser:
            r = self.job("keyshare")
            if r.get("error"):
                raise RuntimeError(f"browser keyshare: {r['error']}")
            fps[0], mfps[0] = r["fingerprint"], r.get("mldsa_fingerprint")
            first = 1
        for c in range(first, N):
            out = must("keyshare", "--dir", self.srv, "--state", self.st[c], "--party", c)
            fps[c] = re.search(r"fingerprint ([0-9a-f]{16})", out).group(1)
            if pq:
                mfps[c] = re.search(r"ML-DSA fingerprint ([0-9a-f]+)", out).group(1)
        fp = [fps[c] for c in range(N)]
        mfp = [mfps[c] for c in range(N)] if pq else None
        if self.browser:
            json.dump({"fingerprints": fp, "mldsa_fingerprints": mfp},
                      open(os.path.join(self.data, "fingerprints.json"), "w"))
            self._ok(self.job("pin"), "pin")
        for c in range(first, N):
            must("pin", "--dir", self.srv, "--state", self.st[c], "--fingerprints", *fp,
                 *(["--mldsa-fingerprints", *mfp] if pq else []))
        must("combinekeys", "--dir", self.srv)
        if pq:
            for step in ("pqkey", "pqpair", "pqopen"):
                if self.browser:
                    self._ok(self.job(step), step)
                for c in range(first, N):
                    must(step, "--dir", self.srv, "--state", self.st[c])

    @staticmethod
    def _ok(r, what):
        if r.get("error"):
            raise RuntimeError(f"browser {what}: {r['error']}")
        return r

    # ---- data of a round
    def give(self, c, k, F=None, y=None):
        """Clinic c's new images of this round: part k of its data, explicit features, or none (k None)."""
        if self.browser and c == 0:
            if k is not None:
                have = {f["file"] for f in self.man["clinics"]["clinic0"]}
                self.man["clinics"]["clinic0"] += [f for f in self.imgs[k] if f["file"] not in have]
                self._man()
            return
        if k is None and F is None:
            self.src[c] = None
            return
        if F is None:
            F, y = self.parts[(c, k)][1], self.parts[(c, k)][2]
        path = self.ff(c, f"{k}")
        np.savez(path, X=F, y=y)
        self.src[c] = path

    def _src(self, c):
        return ["--features", self.src[c]] if self.src.get(c) else ["--empty"]

    # ---- steps: (ok, message)
    def announce(self, c, r):
        name = f"ann_{c}_r{r}.json"
        if self.browser and c == 0:
            x = self.job("announce")
            return not x.get("error"), x.get("error") or "", x
        good, out, sec = tool("announce", "--dir", self.srv, "--state", self.st[c], *self._src(c), "--out",
                              os.path.join(self.srv, name))
        return good, out, {"s": sec}

    def encrypt(self, c, r, anns=True, dp=None):
        if self.browser and c == 0:
            x = self.job("encrypt", **({"announcements": [f"ann_{q}_r{r}.json" for q in range(self.N)]}
                                       if anns else {}))
            return not x.get("error"), x.get("error") or "", x
        args = ["encrypt", "--dir", self.srv, "--state", self.st[c], *self._src(c), "--out",
                os.path.join(self.srv, f"upd_{c}_r{r}.npz")]
        if anns:
            args += ["--announcements", *[os.path.join(self.srv, f"ann_{q}_r{r}.json") for q in range(self.N)]]
        if dp:
            args += ["--dp-eps", dp]
        good, out, sec = tool(*args)
        return good, out, {"s": sec}

    def ups(self, r, names=None):
        return names or [f"upd_{c}_r{r}.npz" for c in range(self.N)]

    def decshare(self, c, r, names=None):
        out_name = f"share_{c}_r{r}.npz"
        if self.browser and c == 0:
            x = self.job("decshare", updates=self.ups(r, names))
            return not x.get("error"), x.get("error") or "", x
        good, out, sec = tool("decshare", "--dir", self.srv, "--state", self.st[c], "--updates",
                              *[os.path.join(self.srv, u) for u in self.ups(r, names)], "--out",
                              os.path.join(self.srv, out_name))
        return good, out, {"s": sec}

    def apply(self, c, r, holdout=True):
        shs = [f"share_{q}_r{r}.npz" for q in range(self.N)]
        if self.browser and c == 0:
            x = self.job("apply", updates=self.ups(r), shares=shs)
            return not x.get("error"), x.get("error") or "", x
        good, out, sec = tool("apply", "--dir", self.srv, "--state", self.st[c], "--updates",
                              *[os.path.join(self.srv, u) for u in self.ups(r)], "--shares",
                              *[os.path.join(self.srv, s) for s in shs],
                              *(["--holdout", self.ff(c, "hold")] if holdout else []))
        return good, out, {"s": sec}

    def model(self, c):
        """(G, C) of clinic c's model."""
        if self.browser and c == 0:
            st = self.memory()
            v = np.frombuffer(st["model.f64"], dtype=np.float64)
            return unpack(v, D, self.K)
        m = np.load(os.path.join(self.st[c], "model.npz"))
        return m["G"], m["C"]

    def close(self):
        if self.browser:
            try:
                self.stop_edge()
            except Exception:
                if self.edge:
                    self.edge.kill()
            for s in self.servers:
                s.shutdown()


def every(results, phrase=None, good=False):
    """All results ok (good=True) or all refused with `phrase` in the message."""
    if good:
        return all(g for g, _, _ in results)
    return all((not g) and (phrase is None or phrase in m) for g, m, _ in results)


def msgs(results):
    return [(g, (m or "")[-240:]) for g, m, _ in results]


# ----------------------------------------------------------------------------------------------- one run
def run(flag, seed, N, pq, port=None):
    parts, K = split(flag, seed, N)
    work = tempfile.mkdtemp(prefix="guard_")
    fed = Fed(work, flag, parts, K, N, pq, port)
    res = {"dataset": flag, "seed": seed, "clinics": N, "pq": pq, "K": K, "browser": fed.browser}
    try:
        fed.setup()
        base = os.path.join(work, "base")
        if not fed.browser:
            shutil.copytree(fed.srv, os.path.join(base, "cons"))
            for c in range(N):
                shutil.copytree(fed.st[c], os.path.join(base, f"s{c}"))
        # ------------------------------------------------------------------ R1 honest (S0)
        for c in range(N):
            fed.give(c, "r1")
        a = [fed.announce(c, 1) for c in range(N)]
        e = [fed.encrypt(c, 1) for c in range(N)]
        restart = None
        if fed.browser:                    # T5: the browser closed and started again on the same profile
            fed.stop_edge()
            hello = fed.start_edge()
            restart = {"restored_files": hello.get("restored_from_indexeddb"),
                       "storage_persist": hello.get("storage_persist")}
        d = [fed.decshare(c, 1) for c in range(N)]
        p = [fed.apply(c, 1) for c in range(N)]
        truth = [stats_of(parts[(c, "r1")][1], parts[(c, "r1")][2], K) for c in range(N)]
        if fed.browser:          # the browser's own plaintext statistics (its features come from ONNX, not PyTorch)
            own0 = np.frombuffer(fed.memory()["own_round_1.f64"], dtype=np.float64)
            truth[0] = unpack(own0, D, K)
        Gt, Ct = sum(t[0] for t in truth), sum(t[1] for t in truth)
        Gn, Cn = fed.model(1)
        rel = float(np.linalg.norm(pack(Gn, Cn) - pack(Gt, Ct)) / np.linalg.norm(pack(Gt, Ct)))
        s0 = {"announce_ok": every(a, good=True), "encrypt_ok": every(e, good=True),
              "decshare_ok": every(d, good=True), "apply_ok": every(p, good=True),
              "holdout_kept_all": all("joint model kept" in m for g, m, _ in p if g and "hold-out" in m)
              and all(x.get("accepted", True) for g, m, x in p if isinstance(x, dict)),
              "rel_err_vs_plaintext_clinic1": rel, "messages": msgs(p)}
        if fed.browser:
            Gb, Cb = fed.model(0)
            s0["browser_vs_native_max_abs"] = float(max(np.abs(Gb - Gn).max(), np.abs(Cb - Cn).max()))
            s0["browser_apply"] = {k: p[0][2].get(k) for k in ("trace", "declared", "holdout_acc_joint",
                                                               "holdout_acc_local", "accepted", "source")}
            res["T5_restart"] = dict(restart, round_ok=s0["decshare_ok"] and s0["apply_ok"])
        res["S0"] = s0
        # ------------------------------------------------------------------ cost of the checks (in process)
        if not fed.browser:
            res["cost"] = native_cost(fed, K)
            res["cost"]["announce_subprocess_s"] = [x.get("s") for _, _, x in a]
        # ------------------------------------------------------------------ S0dp (natives, on a copy)
        if not fed.browser:
            res["S0dp"] = dp_round(work, base, fed, parts, K, N)
        # ------------------------------------------------------------------ backup / restore (browser)
        if fed.browser:
            res["T5_backup"] = backup_restore(fed)
        # ------------------------------------------------------------------ R2 thin (S1a)
        fed.give(0, None)
        fed.give(1, "r2")
        for c in range(2, N):
            fed.give(c, None)
        snap = {c: _listing(fed.st[c]) for c in range(N) if not (fed.browser and c == 0)}
        a = [fed.announce(c, 2) for c in range(N)]
        srv_before = set(os.listdir(fed.srv))
        e = [fed.encrypt(c, 2) for c in range(N)]
        s1a = {"announce_ok": every(a, good=True), "all_postponed": every(e, "postponed"),
               "no_update_written": not any(n.startswith("upd_") and n.endswith("_r2.npz")
                                            for n in set(os.listdir(fed.srv)) - srv_before),
               "native_states_unchanged": all(_listing(fed.st[c]) == snap[c] for c in snap), "messages": msgs(e)}
        if fed.browser:
            st = fed.memory()
            s1a["browser_state_unchanged"] = "upd_r2.npz" not in st and "own_round_2.f64" not in st
        res["S1a"] = s1a
        # ------------------------------------------------------------------ R2 poisoned (S4)
        for c in range(N - 1):
            fed.give(c, "r2")
        honest_in_model = N * N_R1 + (N - 1) * N_R2
        _, Fp, yp = parts[(None, "poison")]
        Fp, yp = Fp[:2 * honest_in_model], (yp[:2 * honest_in_model] + 1) % K
        fed.give(N - 1, "poison", Fp, yp)
        a = [fed.announce(c, 2) for c in range(N)]
        e = [fed.encrypt(c, 2) for c in range(N)]
        d = [fed.decshare(c, 2) for c in range(N)]
        p = [fed.apply(c, 2) for c in range(N - 1)]
        p_liar = fed.apply(N - 1, 2, holdout=False)      # the poisoning clinic stays in step (it declared honestly)
        _, Ft, yt = parts[(None, "test")]
        s4 = {"steps_ok": every(a + e + d + p + [p_liar], good=True), "clinics": [],
              "failed_steps": [m[-300:] for g, m, _ in a + e + d + p + [p_liar] if not g]}
        for c in range(N - 1):
            G, C = fed.model(c)
            own = [stats_of(parts[(c, k)][1], parts[(c, k)][2], K) for k in ("r1", "r2")]
            Go, Co = own[0][0] + own[1][0], own[0][1] + own[1][1]
            info = p[c][2] if fed.browser and c == 0 else _acceptance(fed.st[c], 2)
            s4["clinics"].append({
                "clinic": c, "rejected": not info.get("accepted", True),
                "holdout_acc_joint": info.get("holdout_acc_joint"), "holdout_acc_local": info.get("holdout_acc_local"),
                "test_acc_model": accuracy(G, C, LAM, Ft, yt), "test_acc_own_data": accuracy(Go, Co, LAM, Ft, yt)})
        Gall = sum(stats_of(parts[(c, k)][1], parts[(c, k)][2], K)[0] for c in range(N - 1) for k in ("r1", "r2"))
        Call = sum(stats_of(parts[(c, k)][1], parts[(c, k)][2], K)[1] for c in range(N - 1) for k in ("r1", "r2"))
        Gp, Cp = stats_of(Fp, yp, K)
        Gl1, Cl1 = stats_of(parts[(N - 1, "r1")][1], parts[(N - 1, "r1")][2], K)
        s4["test_acc_if_poisoned_joint_kept"] = accuracy(Gall + Gp + Gl1, Call + Cp + Cl1, LAM, Ft, yt)
        s4["all_rejected"] = all(x["rejected"] for x in s4["clinics"])
        s4["not_below_own"] = all(x["test_acc_model"] >= x["test_acc_own_data"] - 0.02 for x in s4["clinics"])
        res["S4"] = s4
        # ------------------------------------------------------------------ R3: thin sum (S1b), tamper (S3), liar (S2)
        fed.give(0, "r3")
        fed.give(1, "r3")
        for c in range(2, N):
            fed.give(c, None)
        e = [fed.encrypt(c, 3, anns=False) for c in range(N)]
        d = [fed.decshare(c, 3) for c in range(N)]
        shares = [n for n in os.listdir(fed.srv) if n.startswith("share_") and n.endswith("_r3.npz")]
        res["S1b"] = {"encrypt_ok": every(e, good=True), "all_refused": every(d, "(nearly) alone"),
                      "no_share_written": not shares, "messages": msgs(d)}
        blobs, meta = hf.load_update(os.path.join(fed.srv, "upd_0_r3.npz"))
        hf.save_update(os.path.join(fed.srv, "upd_0_r3_t.npz"), blobs, dict(meta, n_images=meta["n_images"] + 5))
        names = ["upd_0_r3_t.npz"] + [f"upd_{c}_r3.npz" for c in range(1, N)]
        d = [fed.decshare(c, 3, names) for c in range(N)]
        shares = [n for n in os.listdir(fed.srv) if n.startswith("share_") and n.endswith("_r3.npz")]
        res["S3"] = {"all_refused": all((not g) and ("signature" in m) for g, m, _ in d),
                     "no_share_written": not shares, "messages": msgs(d)}
        liar = N - 1                       # re-signs its empty update with a false count, with its own keys
        upd = os.path.join(fed.srv, f"upd_{liar}_r3.npz")
        blobs, meta = hf.load_update(upd)
        meta = dict(meta, n_images=N_R3)
        ctx = f"update|party={liar}|round=3|n={N_R3}"
        ct, sig = os.path.join(work, "liar.ct"), os.path.join(work, "liar.sig")
        open(ct, "wb").write(blobs[0])
        mhe.run("sign", "-state", fed.st[liar], "-in", ct, "-context", ctx, "-out", sig)
        if pq:
            meta["mldsa"] = KA.sign_blob(fed.st[liar], ct, "mldsa|" + ctx).hex()
        hf.save_update(upd, [blobs[0], open(sig, "rb").read()], meta)
        d = [fed.decshare(c, 3) for c in range(N)]
        p = [fed.apply(c, 3, holdout=False) for c in range(N - 1)]
        blocked = [os.path.exists(os.path.join(fed.st[c], "blocked.json")) for c in range(N - 1)
                   if not (fed.browser and c == 0)]
        if fed.browser:
            blocked.insert(0, "blocked.json" in fed.memory())
        for c in range(N - 1):
            fed.give(c, "r3")
        e4 = [fed.encrypt(c, 4, anns=False) for c in range(N - 1)]
        d4 = [fed.decshare(c, 4, [f"upd_{q}_r3.npz" for q in range(N)]) for c in range(N - 1)]
        res["S2"] = {"shares_issued": every(d, good=True), "all_detected": every(p, "declared"),
                     "all_blocked": all(blocked), "later_refused": every(e4 + d4, "blocked"),
                     "messages": msgs(p), "later_messages": msgs(e4 + d4)}
        if fed.browser:
            res["harness"] = harness(fed)
            res["browser_steps"] = fed.steps
            res["browser"] = {"ua": "edge headless"}
    finally:
        fed.close()
        shutil.rmtree(work, ignore_errors=True)
    return res


def _listing(d):
    return sorted((f, os.stat(os.path.join(d, f)).st_mtime_ns) for f in os.listdir(d))


def _acceptance(state, r):
    p = os.path.join(state, f"acceptance_round_{r}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def native_cost(fed, K):
    """In-process time of the new checks at clinic 1 (copies of its state; no subprocess start)."""
    cons = json.load(open(os.path.join(fed.srv, "consortium.json")))
    tmp = tempfile.mkdtemp(prefix="guard_cost_")
    st = os.path.join(tmp, "s1")
    shutil.copytree(fed.st[1], st)
    out = {}
    try:
        ns = argparse.Namespace(dir=fed.srv, state=st, tolerance=0.02, holdout=fed.ff(1, "hold"),
                           announcements=[os.path.join(fed.srv, f"ann_{c}_r1.json") for c in range(fed.N)])
        n1 = len(fed.parts[(1, "r1")][2])
        t0 = time.perf_counter()
        counts = CT._verify_announcements(ns, cons, 1, 1, n1, list(range(fed.N)))
        CT._isolated(counts, fed.N, 1)
        out["announcements_and_rule_s"] = time.perf_counter() - t0
        metas = [hf.load_update(os.path.join(fed.srv, f"upd_{c}_r1.npz"))[1] for c in range(fed.N)]
        G, C = np.load(os.path.join(fed.st[1], "model.npz"))["G"], np.load(os.path.join(fed.st[1], "model.npz"))["C"]
        v = pack(G, C)
        t0 = time.perf_counter()
        CT._count_check(ns, cons, v, metas, 1)
        out["count_check_s"] = time.perf_counter() - t0
        model = {"G": np.zeros((D, D)), "C": np.zeros((D, K)), "noise_var": 0.0}
        os.remove(os.path.join(st, "own_cum.npz"))
        t0 = time.perf_counter()
        CT._accept(ns, cons, model, G, C, 0.0, 1)
        out["holdout_check_s"] = time.perf_counter() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["total_s"] = sum(out.values())
    return out


def dp_round(work, base, fed, parts, K, N):
    """R1 with --dp-eps 1 at every clinic on a copy of the consortium after setup: the count check must pass."""
    w = os.path.join(work, "dp")
    shutil.copytree(base, w)
    g = Fed.__new__(Fed)
    g.__dict__.update(fed.__dict__)
    g.srv, g.st, g.src = os.path.join(w, "cons"), [os.path.join(w, f"s{c}") for c in range(N)], {}
    for c in range(N):
        g.give(c, "r1")
    a = [g.announce(c, 1) for c in range(N)]
    e = [g.encrypt(c, 1, dp=1) for c in range(N)]
    d = [g.decshare(c, 1) for c in range(N)]
    p = [g.apply(c, 1, holdout=False) for c in range(N)]
    found = [re.search(r"count check: ([0-9.]+) images in the sum, (\d+) declared, tolerance ([0-9.e+-]+)", m)
             for _, m, _ in p]
    return {"all_applied": every(a + e + d + p, good=True),
            "count_check": [(float(x.group(1)), int(x.group(2)), float(x.group(3))) if x else None for x in found],
            "messages": msgs(p)}


def backup_restore(fed):
    data, dbg = fed.data, fed.hub.dbg
    pw = "correct horse battery 7"
    open(os.path.join(data, "password.txt"), "w").write(pw)
    before = fed.memory()
    r = fed.job("backup")
    out = {"backup_ok": not r.get("error"), "backup_bytes": r.get("backup_bytes"), "error": r.get("error")}
    bk = open(os.path.join(dbg, "backup.bin"), "rb").read()
    shutil.copy(os.path.join(dbg, "backup.bin"), os.path.join(data, "backup.bin"))
    # no state file's bytes in the backup, raw or base64
    import base64
    leaks = []
    for n, b in before.items():
        if len(b) < 32:
            continue
        for i in range(0, len(b) - 32, max(1, (len(b) - 32) // 8)):
            w = b[i:i + 32]
            if w in bk or base64.b64encode(w)[:40] in bk:
                leaks.append(n)
                break
    out["state_bytes_in_backup"] = leaks
    # a fresh profile: empty state; wrong password refused; right one restores
    fed.stop_edge()
    hello = fed.start_edge(os.path.join(fed.work, "edge2"))
    out["fresh_profile_restored_files"] = hello.get("restored_from_indexeddb")
    open(os.path.join(data, "password.txt"), "w").write("wrong password 123")
    r = fed.job("restore")
    st = fed.memory()
    out["wrong_password"] = {"refused": bool(r.get("refused")), "error": r.get("error"), "state_files_after": len(st)}
    open(os.path.join(data, "password.txt"), "w").write(pw)
    r = fed.job("restore")
    st = fed.memory()
    out["right_password"] = {"ok": not r.get("error"), "error": r.get("error"),
                             "state_equal": sorted(st) == sorted(before) and all(st[n] == before[n] for n in before)}
    return out


def harness(fed):
    """index.html with an aggregator on a non-loopback address: it must not start; names with ../ ignored."""
    import web_clinic as W
    ip = lan_ip()
    out = {"lan_ip_available": ip is not None}
    hub2 = W.Hub(os.path.join(fed.work, "data"), os.path.join(fed.work, "h2"))
    agg = None
    if ip:
        agg = ThreadingHTTPServer(("0.0.0.0", fed.port + 2), W.aggregator_handler(hub2, fed.page))
        threading.Thread(target=agg.serve_forever, daemon=True).start()
        url = f"http://{ip}:{fed.port + 2}"
    else:
        url = "http://192.0.2.1:9"         # TEST-NET-1: not loopback, not reachable
    flag = os.path.join(fed.hub.dbg, "harness_refused.json")
    if os.path.exists(flag):
        os.remove(flag)
    e = subprocess.Popen([W.EDGE, "--headless=new", f"--user-data-dir={os.path.join(fed.work, 'edge_h')}",
                          "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                          f"{fed.page}/index.html?party=0&agg={url}"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while not os.path.exists(flag) and time.time() - t0 < 60:
        time.sleep(0.5)
    time.sleep(3)
    e.terminate()
    out["refused_reported"] = os.path.exists(flag)
    out["requests_to_aggregator"] = list(hub2.agg_paths)
    if agg:
        agg.shutdown()
    # the app: names leaving the server folder, listed by the aggregator, are ignored
    fed.hub.inject = [{"name": "../state/mhe_pins.json", "size": 3, "mtime": 1},
                      {"name": "/state/x", "size": 3, "mtime": 1}, {"name": "..", "size": 3, "mtime": 1}]
    r = fed.job("announce")
    fed.hub.inject = []
    out["app_ignored_names"] = r.get("ignored_names")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="dataset:seed:clinics:pq")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"native": [], "browser": []}
    for i, spec in enumerate(a.runs):
        flag, seed, n, pq = spec.split(":")
        t0 = time.time()
        r = run(flag, int(seed), int(n), bool(int(pq)), port=(a.port + 4 * i) if a.browser else None)
        r["wall_s"] = time.time() - t0
        res["browser" if a.browser else "native"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "browser_steps"}, default=str)[:3000], flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
