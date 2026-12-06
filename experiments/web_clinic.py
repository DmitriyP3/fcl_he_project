"""Browser clinic: a clinic that takes part in the encrypted federation from a browser tab (apps/web_clinic).

Mixed consortium: clinic 0 runs in headless Microsoft Edge - its images go through the frozen ViT-S in ONNX Runtime
Web (WASM), its sums G, C, n are encrypted, masked and decrypted with mhe, pairmask and pq compiled from the same Go
sources to WASM; clinics 1..N-1 run the native programs. One honest round (N-of-N): key generation, signing keys,
pins, [ML-KEM keys and pair secrets], features, encryption, pairwise masks [ML-KEM mask layer], sum, sealed
decryption shares, decryption in the browser.

The page is served by a static server (origin A, playing the hospital's or a release host); the aggregator (origin B,
another port) only relays files and never serves code. Everything the aggregator receives is recorded and searched
for the browser clinic's secrets.

    python scripts/build_web.py        # once (needs Go, onnx/onnxscript/onnxruntime)
    FCL_PROFILE=v2 python experiments/web_clinic.py --part run
    FCL_PROFILE=v2 python experiments/web_clinic.py --part stats
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from core import mhe  # noqa: E402
from core.analytic import client_stats, lda_weights, pack, unpack  # noqa: E402

OUT = os.path.join(ROOT, "results", "deep_prompts")
APP = os.path.join(ROOT, "apps", "web_clinic")
BUILD = os.path.join(APP, "build")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FLAGS = ["pathmnist", "dermamnist", "octmnist", "tissuemnist"]
GRID_N = [3, 5]
SEED = 401
N_IMG = 150
N_HELD = 3000
THREAD_RUNS = [1, 4]          # descriptive: browser inference threads (pathmnist, N 3, classical)
LOG_SCALE, LOG_SMUDGE = 100, 64
D = 384
TYPES = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
         ".json": "application/json", ".png": "image/png"}


# ----------------------------------------------------------------------------------------------- data
def make_data(flag, n_clinics, seed, out):
    """n_clinics x N_IMG training images of `flag` as PNG (what a clinic would pick from its disk) + the stored
    PyTorch features of the same images (data/decrypt_model/<flag>_train_v2.npz, profile v2)."""
    import medmnist_images as MI
    from PIL import Image
    z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(z["idx"]), N_IMG * n_clinics, replace=False)
    idx, F, y = z["idx"][pick], z["F"][pick], z["y"][pick].astype(int).ravel()
    order = np.argsort(idx)
    idx, F, y = idx[order], F[order], y[order]
    ims = np.zeros((len(idx), 224, 224, 3), np.uint8)
    for pos, chunk in MI.stream224(flag, "train", idx, chunk=128):
        ims[pos] = chunk if chunk.ndim == 4 else chunk[..., None]
    perm = rng.permutation(len(idx))
    idx, F, y, ims = idx[perm], F[perm], y[perm], ims[perm]
    man = {"flag": flag, "K": int(z["y"].max()) + 1, "clinics": {}}
    for c in range(n_clinics):
        d = os.path.join(out, f"clinic{c}")
        os.makedirs(d, exist_ok=True)
        files = []
        for j in range(c * N_IMG, (c + 1) * N_IMG):
            im = ims[j]
            gray = (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all()
            name = f"img_{idx[j]:06d}.png"
            Image.fromarray(im[..., 0] if gray else im).save(os.path.join(d, name))
            files.append({"file": name, "label": int(y[j]), "idx": int(idx[j])})
        man["clinics"][f"clinic{c}"] = files
        sl = slice(c * N_IMG, (c + 1) * N_IMG)
        np.savez(os.path.join(out, f"ref_clinic{c}.npz"), F=F[sl], y=y[sl])
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f)
    return man


def stats_vector(F, y, K):
    G, C = client_stats(np.asarray(F, np.float64), y, K)
    return np.concatenate([pack(G, C), np.bincount(y, minlength=K).astype(float)])


def lda_from(vec, K):
    nG = D * (D + 1) // 2
    G, C = unpack(vec[:nG + D * K], D, K)
    return lda_weights(G, C, vec[nG + D * K:nG + D * K + K])


# ----------------------------------------------------------------------------------------------- servers
class Hub:
    def __init__(self, data_dir, work):
        self.data, self.srv, self.dbg = data_dir, os.path.join(work, "server"), os.path.join(work, "debug")
        os.makedirs(self.srv)
        os.makedirs(self.dbg)
        self.jobs, self.done, self.hello = queue.Queue(), queue.Queue(), queue.Queue()
        self.received = open(os.path.join(work, "aggregator_received.bin"), "wb")     # every body the aggregator got
        self.agg_paths = []
        self.lock = threading.Lock()


def _headers(h, code, ctype, n, origin=None):
    h.send_response(code)
    h.send_header("Content-Type", ctype)
    h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(n))
    if origin:      # aggregator: cross-origin, readable by the page only through CORS
        h.send_header("Access-Control-Allow-Origin", origin)
        h.send_header("Access-Control-Allow-Methods", "GET, PUT, POST")
        h.send_header("Access-Control-Allow-Headers", "Content-Type")
        h.send_header("Cross-Origin-Resource-Policy", "cross-origin")
    else:           # page origin: cross-origin isolated (threads of ONNX Runtime Web need SharedArrayBuffer)
        h.send_header("Cross-Origin-Opener-Policy", "same-origin")
        h.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        h.send_header("Cross-Origin-Resource-Policy", "same-origin")
    h.end_headers()


def static_handler(hub):
    class S(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body=b"", ctype="application/octet-stream"):
            _headers(self, code, ctype, len(body))
            if body:
                self.wfile.write(body)

        def do_GET(self):
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            if path in ("/", "/index.html"):
                p = os.path.join(APP, "index.html")
            elif path.startswith("/build/"):
                p = os.path.join(BUILD, os.path.basename(path))
            elif path.startswith("/data/"):           # the clinic's own disk (a file picker in real use)
                p = os.path.normpath(os.path.join(hub.data, path[6:]))
                if not p.startswith(hub.data):
                    return self.send(404)
            else:
                p = os.path.join(APP, os.path.basename(path))
            if not os.path.isfile(p):
                return self.send(404)
            with open(p, "rb") as f:
                self.send(200, f.read(), TYPES.get(os.path.splitext(p)[1], "application/octet-stream"))

        def do_PUT(self):             # test-only channel of the experiment (values to check); not the aggregator
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            b = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not path.startswith("/debug/"):
                return self.send(404)
            with open(os.path.join(hub.dbg, os.path.basename(path[7:])), "wb") as f:
                f.write(b)
            self.send(200, b"{}", "application/json")
    return S


def aggregator_handler(hub, page_origin):
    class G(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body=b"", ctype="application/json"):
            _headers(self, code, ctype, len(body), origin=page_origin)
            if body:
                self.wfile.write(body)

        def _body(self):
            b = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with hub.lock:
                hub.received.write(b)
                hub.received.flush()
            return b

        def do_OPTIONS(self):
            self.send(204)

        def do_GET(self):
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            hub.agg_paths.append(path)
            if path == "/api/list":
                out = [{"name": n, "size": os.path.getsize(os.path.join(hub.srv, n)),
                        "mtime": os.stat(os.path.join(hub.srv, n)).st_mtime_ns}
                       for n in sorted(os.listdir(hub.srv)) if os.path.isfile(os.path.join(hub.srv, n))]
                return self.send(200, json.dumps(out).encode())
            if path == "/api/job":
                try:
                    return self.send(200, json.dumps(hub.jobs.get(timeout=5)).encode())
                except queue.Empty:
                    return self.send(204)
            if path.startswith("/srv/"):
                p = os.path.join(hub.srv, os.path.basename(path[5:]))
                if os.path.isfile(p):
                    with open(p, "rb") as f:
                        return self.send(200, f.read(), "application/octet-stream")
            return self.send(404)

        def do_PUT(self):
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            hub.agg_paths.append(path)
            b = self._body()
            if not path.startswith("/srv/"):
                return self.send(404)
            p = os.path.join(hub.srv, os.path.basename(path[5:]))
            with open(p, "wb") as f:
                f.write(b)
            st = os.stat(p)
            self.send(200, json.dumps({"size": st.st_size, "mtime": st.st_mtime_ns}).encode())

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            hub.agg_paths.append(path)
            b = json.loads(self._body() or b"{}")
            (hub.done if path == "/api/done" else hub.hello).put(b)
            self.send(200, b"{}")
    return G


# ----------------------------------------------------------------------------------------------- one run
def run_one(flag, N, pq, threads, data_dir, port, work):
    man = json.load(open(os.path.join(data_dir, "manifest.json")))
    K = man["K"]
    hub = Hub(data_dir, work)
    page_origin = f"http://127.0.0.1:{port}"
    s1 = ThreadingHTTPServer(("127.0.0.1", port), static_handler(hub))
    s2 = ThreadingHTTPServer(("127.0.0.1", port + 1), aggregator_handler(hub, page_origin))
    for s in (s1, s2):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    res = {"flag": flag, "N": N, "pq": pq, "threads": threads, "browser_steps": [], "native_s": {}}
    jid = [0]

    def browser(kind, **kw):
        jid[0] += 1
        hub.jobs.put({"id": jid[0], "kind": kind, **kw})
        r = hub.done.get(timeout=1800)
        if r.get("error") or r.get("code", 0) != 0:
            raise RuntimeError(f"browser step failed: {json.dumps(r)[:2000]}")
        step = {"kind": kind, "bin": kw.get("bin"), "cmd": (kw.get("args") or [""])[0], "ms": r["ms"]}
        for k in ("run_ms", "model_load_ms", "features_ms", "images", "sync_in", "uploaded", "state_files",
                  "p_files", "srv_files"):
            if k in r:
                step[k] = r[k]
        res["browser_steps"].append(step)
        return r

    def native(fn, *a):
        t0 = time.perf_counter()
        out = fn(*a)
        key = a[0] if fn is mhe.run else f"{a[0]} {a[1]}" if a[0] == "pq" else a[0]
        res["native_s"][key] = res["native_s"].get(key, 0.0) + time.perf_counter() - t0
        return out

    EXCL = r"^u\d+\.ct$|^share\d+\.(bin|pq)$"
    SRV = hub.srv
    st = [None] + [os.path.join(work, f"s{i}") for i in range(1, N)]
    priv = [None] + [os.path.join(work, f"p{i}") for i in range(1, N)]
    for p in priv[1:]:
        os.makedirs(p)
    edge = subprocess.Popen([EDGE, "--headless=new", f"--user-data-dir={os.path.join(work, 'edge')}", "--no-first-run",
                             "--no-default-browser-check", "--disable-extensions",
                             "--disable-background-timer-throttling",
                             f"{page_origin}/index.html?party=0&agg=http://127.0.0.1:{port + 1}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        res["browser"] = hub.hello.get(timeout=300)
        t_setup = time.perf_counter()
        mhe.run("setup", "-dir", SRV, "-parties", N, "-threshold", N, "-logscale", LOG_SCALE, "-logsmudge", LOG_SMUDGE)
        browser("run", bin="mhe", args=["keyshare", "-dir", "/srv", "-state", "/state", "-party", "0"], exclude=EXCL)
        for i in range(1, N):
            native(mhe.run, "keyshare", "-dir", SRV, "-state", st[i], "-party", i)
        mhe.run("combinekeys", "-dir", SRV)
        browser("run", bin="mhe", args=["signkey", "-dir", "/srv", "-state", "/state", "-party", "0"], exclude=EXCL)
        for i in range(1, N):
            native(mhe.run, "signkey", "-dir", SRV, "-state", st[i], "-party", i)
        browser("run", bin="mhe", args=["pin", "-dir", "/srv", "-state", "/state", "-trust-dir"], exclude=EXCL)
        for i in range(1, N):
            native(mhe.run, "pin", "-dir", SRV, "-state", st[i], "-trust-dir")
        if pq:
            for cmd in ("keygen", "pairgen", "pairopen"):
                browser("run", bin="pq", args=[cmd, "-dir", "/srv", "-state", "/state"], exclude=EXCL)
                for i in range(1, N):
                    native(mhe.run_helper, "pq", cmd, "-dir", SRV, "-state", st[i])
        res["setup_wall_s"] = time.perf_counter() - t_setup
        n_setup = len(res["browser_steps"])
        # the round
        browser("features", clinic="clinic0", out="/p/v.f64", debug_feats="feats0.f64", threads=threads)
        browser("run", bin="mhe", args=["encrypt", "-dir", "/srv", "-in", "/p/v.f64", "-out", "/p/u.ct"], exclude=EXCL)
        browser("run", bin="pairmask", args=["-dir", "/srv", "-state", "/state", "-round", "1", "-in", "/p/u.ct",
                                             "-out", "/p/u.ct"], exclude=EXCL)
        if pq:
            browser("run", bin="pq", args=["mask", "-dir", "/srv", "-state", "/state", "-round", "1", "-in", "/p/u.ct",
                                           "-out", "/p/u.ct"], exclude=EXCL)
        browser("cp", **{"from": "/p/u.ct", "to": "/srv/u0.ct"})
        vs = [None]
        for i in range(1, N):
            ref = np.load(os.path.join(data_dir, f"ref_clinic{i}.npz"))
            vs.append(stats_vector(ref["F"], ref["y"], K))
            v = os.path.join(priv[i], "v.f64")
            mhe.write_vec(v, vs[i])
            c = os.path.join(priv[i], "u.ct")
            native(mhe.run, "encrypt", "-dir", SRV, "-in", v, "-out", c)
            native(mhe.run_helper, "pairmask", "-dir", SRV, "-state", st[i], "-round", 1, "-in", c, "-out", c)
            if pq:
                native(mhe.run_helper, "pq", "mask", "-dir", SRV, "-state", st[i], "-round", 1, "-in", c, "-out", c)
            shutil.copy(c, os.path.join(SRV, f"u{i}.ct"))
        mhe.run("add", "-dir", SRV, "-out", os.path.join(SRV, "sum.ct"),
                *[os.path.join(SRV, f"u{i}.ct") for i in range(N)])
        if pq:
            browser("run", bin="mhe", args=["decshare", "-dir", "/srv", "-state", "/state", "-in", "/srv/sum.ct",
                                            "-out", "/p/sh.bin"], exclude=EXCL)
            browser("run", bin="pq", args=["hseal", "-dir", "/srv", "-state", "/state", "-to", "all",
                                           "-in", "/p/sh.bin", "-out", "/srv/share0.pq"], exclude=EXCL)
            for i in range(1, N):
                plain = os.path.join(priv[i], "share.bin")
                native(mhe.run, "decshare", "-dir", SRV, "-state", st[i], "-in", os.path.join(SRV, "sum.ct"),
                       "-out", plain)
                native(mhe.run_helper, "pq", "hseal", "-dir", SRV, "-state", st[i], "-to", "all", "-in", plain,
                       "-out", os.path.join(SRV, f"share{i}.pq"))
            for i in range(N):
                browser("run", bin="pq", args=["hopen", "-state", "/state", "-in", f"/srv/share{i}.pq",
                                               "-out", f"/p/o{i}.bin"], exclude=r"^u\d+\.ct$")
            browser("run", bin="mhe", args=["combinedec", "-dir", "/srv", "-in", "/srv/sum.ct", "-out", "/p/sum.f64",
                                            *[f"/p/o{i}.bin" for i in range(N)]], exclude=r"^u\d+\.ct$")
        else:
            browser("run", bin="mhe", args=["decshare", "-dir", "/srv", "-state", "/state", "-in", "/srv/sum.ct",
                                            "-out", "/srv/share0.bin", "-seal"], exclude=EXCL)
            for i in range(1, N):
                native(mhe.run, "decshare", "-dir", SRV, "-state", st[i], "-in", os.path.join(SRV, "sum.ct"),
                       "-out", os.path.join(SRV, f"share{i}.bin"), "-seal")
            browser("run", bin="mhe", args=["combinedec", "-dir", "/srv", "-state", "/state", "-in", "/srv/sum.ct",
                                            "-out", "/p/sum.f64", *[f"/srv/share{i}.bin" for i in range(N)]],
                    exclude=r"^u\d+\.ct$")
        round_steps = res["browser_steps"][n_setup:]
        mem = browser("memory")
        state_files = [p for p, _ in mem["state_files"]]
        browser("debug_upload", files=[["/p/v.f64", "v0.f64"], ["/p/sum.f64", "sum_browser.f64"],
                                       ["/p/u.ct", "u0_local.ct"]]
                + [[p, "state__" + os.path.basename(p)] for p in state_files])
        # native decryption of the same sum by clinic 1 (classical: sealed shares are opened with its own state)
        if not pq:
            mhe.run("combinedec", "-dir", SRV, "-state", st[1], "-in", os.path.join(SRV, "sum.ct"),
                    "-out", os.path.join(priv[1], "sum.f64"), *[os.path.join(SRV, f"share{i}.bin") for i in range(N)])
    finally:
        try:
            hub.jobs.put({"kind": "quit"})
            time.sleep(0.5)
        finally:
            edge.kill()
            s1.shutdown()
            s2.shutdown()
            hub.received.close()
    # ------------------------------------------------------------------ checks
    dbg = hub.dbg
    vs[0] = np.fromfile(os.path.join(dbg, "v0.f64"), "<f8")
    total = np.sum(vs, axis=0)
    got = np.fromfile(os.path.join(dbg, "sum_browser.f64"), "<f8")[:len(total)]
    res["browser_decrypt_rel_err"] = float(np.abs(got - total).max() / np.abs(total).max())
    if not pq:
        nat = mhe.read_vec(os.path.join(priv[1], "sum.f64"))[:len(total)]
        res["native_decrypt_rel_err"] = float(np.abs(nat - total).max() / np.abs(total).max())
        res["browser_vs_native_rel"] = float(np.abs(nat - got).max() / np.abs(total).max())
    ref0 = np.load(os.path.join(data_dir, "ref_clinic0.npz"))
    fb = np.fromfile(os.path.join(dbg, "feats0.f64"), "<f8").reshape(-1, D)
    cos = (fb * ref0["F"]).sum(1) / (np.linalg.norm(fb, axis=1) * np.linalg.norm(ref0["F"], axis=1))
    res["feature_cos_min"] = float(cos.min())
    res["feature_maxabs"] = float(np.abs(fb - ref0["F"]).max())
    v0py = stats_vector(ref0["F"], ref0["y"], K)
    res["sums_vs_python_rel"] = float(np.abs(vs[0] - v0py).max() / np.abs(v0py).max())
    # classifier: decrypted browser sum vs the same consortium computed only in Python, on held-out images
    z = np.load(os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz"))
    used = {f["idx"] for c in man["clinics"].values() for f in c}
    keep = np.array([int(i) not in used for i in z["idx"]])
    Xh, yh = z["F"][keep][:N_HELD], z["y"][keep][:N_HELD].astype(int).ravel()
    Wb, bb = lda_from(got, K)
    Wp, bp = lda_from(v0py + np.sum(vs[1:], axis=0), K)
    pb, pp = (Xh @ Wb + bb).argmax(1), (Xh @ Wp + bp).argmax(1)
    res["lda_acc_browser"] = float((pb == yh).mean())
    res["lda_acc_python"] = float((pp == yh).mean())
    res["lda_agree"] = float((pb == pp).mean())
    # secrets: none of the browser clinic's secret bytes and none of its plaintext appears in what the aggregator got
    with open(os.path.join(work, "aggregator_received.bin"), "rb") as f:
        blob = f.read()
    for n in os.listdir(SRV):        # and in the server's folder (native clinics' files included)
        with open(os.path.join(SRV, n), "rb") as f:
            blob += b"\0" + f.read()
    probes = {}
    for p in state_files:
        name = os.path.basename(p)
        b = open(os.path.join(dbg, "state__" + name), "rb").read()
        if name == "mhe_party.txt" or name.endswith(".json"):
            continue        # public: the party index and the pinned (public) keys
        if name == "mhe_sig.key":
            b = b[:32]      # Ed25519 private key = seed || public key; the public half is published
        wins = [b] if len(b) <= 128 else [b[o:o + 64] for o in (len(b) // 4, len(b) // 2, 3 * len(b) // 4)]
        probes[name] = [w for w in wins]
    v0b = vs[0].astype("<f8").tobytes()
    probes["plaintext_sums"] = [v0b[o:o + 64] for o in (0, len(v0b) // 2, len(v0b) - 64)]
    res["leak_found"] = {k: any(w in blob for w in ws) for k, ws in probes.items()}
    # positive control: the same windows taken from the browser's own masked update, which the aggregator did get
    u = open(os.path.join(dbg, "u0_local.ct"), "rb").read()
    res["control_found"] = all(u[o:o + 64] in blob for o in (len(u) // 4, len(u) // 2, 3 * len(u) // 4))
    res["leak_probe_bytes"] = len(blob)
    res["aggregator_served_code"] = any(p.endswith((".js", ".mjs", ".wasm", ".html", ".onnx")) for p in hub.agg_paths)
    # cost
    res["round_browser_s"] = sum(s["ms"] for s in round_steps) / 1000
    res["round_browser_crypto_s"] = sum(s["ms"] for s in round_steps if s["kind"] != "features") / 1000
    res["features_s"] = next(s["features_ms"] for s in round_steps if s["kind"] == "features") / 1000
    res["setup_browser_s"] = sum(s["ms"] for s in res["browser_steps"][:n_setup]) / 1000
    res["download_mb"] = sum(os.path.getsize(os.path.join(BUILD, n)) for n in os.listdir(BUILD)) / 1e6 + sum(
        os.path.getsize(os.path.join(APP, n)) for n in ("index.html", "clinic.js", "memfs.js")) / 1e6
    res["update_bytes"] = os.path.getsize(os.path.join(SRV, "u0.ct"))
    return res


def part_run(a):
    if not (os.path.isfile(EDGE) and os.path.isdir(BUILD)):
        raise SystemExit("needs Microsoft Edge and scripts/build_web.py")
    runs = []
    path = os.path.join(OUT, f"web_clinic_runs{a.suffix}.json")
    plan = [(f, N, pq, 0) for f in a.flags for N in a.parties for pq in (False, True)]
    plan += [(a.flags[0], a.parties[0], False, t) for t in a.thread_runs]
    for k, (flag, N, pq, threads) in enumerate(plan):
        work = tempfile.mkdtemp(prefix="webclinic_")
        try:
            data = os.path.join(work, "data")
            make_data(flag, N, a.seed + k, data)
            t0 = time.perf_counter()
            r = run_one(flag, N, pq, threads, data, a.port, work)
            r["image_seed"] = a.seed + k
            r["wall_s"] = time.perf_counter() - t0
            runs.append(r)
            print(f"{flag:12s} N {N} pq {int(pq)} thr {threads}: dec {r['browser_decrypt_rel_err']:.1e} "
                  f"cos {r['feature_cos_min']:.6f} agree {r['lda_agree']:.4f} acc {r['lda_acc_browser']:.3f}/"
                  f"{r['lda_acc_python']:.3f} leak {any(r['leak_found'].values())} round {r['round_browser_s']:.1f} s "
                  f"(crypto {r['round_browser_crypto_s']:.1f}, features {r['features_s']:.1f})", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        with open(path, "w") as f:
            json.dump(runs, f, indent=1)
    print("written", path)


def part_stats(a):
    runs = json.load(open(os.path.join(OUT, f"web_clinic_runs{a.suffix}.json")))
    main = [r for r in runs if r["threads"] == 0]
    H = {}
    H["H1"] = {"desc": "browser decryption of the sum rel. error <= 1e-6 in every run; classical runs: equal to the "
                       "native decryption of the same sum within 1e-6",
               "max_rel_err": max(r["browser_decrypt_rel_err"] for r in main),
               "max_browser_vs_native": max((r["browser_vs_native_rel"] for r in main if not r["pq"]), default=None),
               "n": len(main)}
    H["H1"]["ok"] = H["H1"]["max_rel_err"] <= 1e-6 and (H["H1"]["max_browser_vs_native"] or 0) <= 1e-6
    H["H2"] = {"desc": "browser features vs the stored PyTorch features of the same images: cosine >= 0.9999 for "
                       "every image of every run", "min_cos": min(r["feature_cos_min"] for r in main)}
    H["H2"]["ok"] = H["H2"]["min_cos"] >= 0.9999
    H["H3"] = {"desc": "LDA from the browser-decrypted sum vs the same consortium computed in Python: same prediction "
                       "on >= 99 % of held-out images and accuracy within 0.5 p.p., every run",
               "min_agree": min(r["lda_agree"] for r in main),
               "max_acc_gap_pp": max(abs(r["lda_acc_browser"] - r["lda_acc_python"]) * 100 for r in main)}
    H["H3"]["ok"] = H["H3"]["min_agree"] >= 0.99 and H["H3"]["max_acc_gap_pp"] <= 0.5
    H["H4"] = {"desc": "no secret of the browser clinic (key share, box key, signing seed, ML-KEM keys, pair "
                       "secrets) and no 64-byte window of its plaintext sums appears in anything the aggregator "
                       "received or holds; the aggregator never served code; positive control: windows of the "
                       "browser's own masked update are found in every run",
               "runs_with_leak": [f"{r['flag']} N{r['N']} pq{int(r['pq'])}" for r in main
                                  if any(r["leak_found"].values())],
               "probes": sorted({k for r in main for k in r["leak_found"]}),
               "aggregator_served_code": any(r["aggregator_served_code"] for r in main)}
    H["H4"]["control_found_all_runs"] = all(r["control_found"] for r in main)
    H["H4"]["ok"] = (not H["H4"]["runs_with_leak"] and not H["H4"]["aggregator_served_code"]
                     and H["H4"]["control_found_all_runs"])
    H["H5"] = {"desc": "cost: one round of the browser clinic (features of 150 images + encryption, masks, "
                       "decryption share, decryption) <= 120 s, its cryptographic steps <= 15 s, first download "
                       "<= 150 MB (all threads of this PC)",
               "max_round_s": max(r["round_browser_s"] for r in main),
               "max_crypto_s": max(r["round_browser_crypto_s"] for r in main),
               "download_mb": max(r["download_mb"] for r in main)}
    H["H5"]["ok"] = H["H5"]["max_round_s"] <= 120 and H["H5"]["max_crypto_s"] <= 15 and H["H5"]["download_mb"] <= 150
    desc = {"per_run": [{k: r[k] for k in ("flag", "N", "pq", "threads", "round_browser_s", "round_browser_crypto_s",
                                           "features_s", "setup_browser_s", "lda_acc_browser", "update_bytes")}
                        for r in runs],
            "browser": runs[0]["browser"].get("ua"), "cores": runs[0]["browser"].get("cores"),
            "native_s_first_run": runs[0]["native_s"]}
    steps = {}
    for r in main:
        for s in r["browser_steps"]:
            if s["kind"] == "run":
                steps.setdefault(f"{s['bin']} {s['cmd']}", []).append(s["run_ms"] / 1000)
    desc["browser_step_median_s"] = {k: float(np.median(v)) for k, v in steps.items()}
    out = {"hypotheses": H, "descriptive": desc}
    path = os.path.join(OUT, f"web_clinic_stats{a.suffix}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for k, h in H.items():
        print(k, "OK " if h["ok"] else "NO ", {kk: v for kk, v in h.items() if kk not in ("desc", "ok", "probes")})
    print("written", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["run", "stats"], required=True)
    ap.add_argument("--flags", default=",".join(FLAGS))
    ap.add_argument("--parties", default=",".join(map(str, GRID_N)))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--thread-runs", default=",".join(map(str, THREAD_RUNS)))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--suffix", default="", help="'_dev' for development runs")
    a = ap.parse_args()
    a.flags = a.flags.split(",")
    a.parties = [int(x) for x in a.parties.split(",")]
    a.thread_runs = [int(x) for x in a.thread_runs.split(",") if x]
    part_run(a) if a.part == "run" else part_stats(a)


if __name__ == "__main__":
    main()
