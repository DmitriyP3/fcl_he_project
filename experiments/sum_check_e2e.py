"""End-to-end runs of the sum check (sum_check_protocol): apps/clinic_tool.py and the browser clinic app refuse a
round in which one clinic inflated its C, and apply honest rounds, with and without DP.

One run: N clinics (clinic 0 natively, or in headless Edge with --browser), v2 features / MedMNIST+ images of one
dataset (the data split and the federation of experiments/tool_guard_check.py, imported unchanged).

    R1  honest: announce, encrypt, decshare, apply --holdout (E1); natively also, on a copy, every clinic with
        --dp-eps 1 (E1 dp); in-process cost of the sum check at clinic 1 (E3)
    R2  clinic N-1 sends the G of its 150 new images and 2 x C with labels y -> (y+1) mod K, declared 150 and signed
        with its own keys, through clinic_tool's own encrypt with client_stats replaced; the others 150 honest images
        each; announce, encrypt, decshare, apply at the honest clinics (E2); then R3 encrypt and decshare at the honest
        clinics (refused: blocked)

    FCL_PROFILE=v2 python experiments/sum_check_e2e.py --runs pathmnist:790:3:1 bloodmnist:791:5:0 \
        --out results/deep_prompts/sum_check_e2e_dev.json
    FCL_PROFILE=v2 python experiments/sum_check_e2e.py --browser --runs organamnist:795:3:1 --out ...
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
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "apps"))

import clinic_tool as CT  # noqa: E402,I001
import tool_guard_check as TG  # noqa: E402

from core import he_files as hf  # noqa: E402
from core.analytic import pack  # noqa: E402

BOOST = 2.0
SUM_RE = r"sum check: column norms ([0-9.]+), trace\(C\^T G\^-1 C\) ([0-9.]+), (\d+) declared"

# clinic_tool's own encrypt with client_stats replaced: G of the images, BOOST x C of labels shifted by one
BOOSTED = ("import sys; sys.path.insert(0, sys.argv[1]); import clinic_tool as CT; f = CT.client_stats; "
           "b = float(sys.argv[2]); CT.client_stats = lambda F, y, K: (f(F, y, K)[0], b * f(F, (y + 1) % K, K)[1]); "
           "sys.argv = ['clinic_tool.py'] + sys.argv[3:]; CT.main()")


def boosted_encrypt(fed, c, r):
    args = ["encrypt", "--dir", fed.srv, "--state", fed.st[c], *fed._src(c), "--out",
            os.path.join(fed.srv, f"upd_{c}_r{r}.npz"), "--announcements",
            *[os.path.join(fed.srv, f"ann_{q}_r{r}.json") for q in range(fed.N)]]
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", BOOSTED, os.path.join(ROOT, "apps"), str(BOOST), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return p.returncode == 0, p.stdout + p.stderr, {"s": time.perf_counter() - t0}


def sum_lines(results):
    out = []
    for _, m, x in results:
        f = re.search(SUM_RE, m or "")
        if f:
            out.append({"col": float(f.group(1)), "quad": float(f.group(2)), "declared": int(f.group(3))})
        elif isinstance(x, dict) and x.get("sum_check"):
            sc = x["sum_check"]
            out.append({"col": sc.get("col_norm_sum"), "quad": sc.get("quad"), "declared": sc.get("declared"),
                        "ok": sc.get("ok"), "ms": x.get("sum_check_ms")})
        else:
            out.append(None)
    return out


def dp_round(work, base, fed, N):
    """R1 with --dp-eps 1 at every clinic on a copy of the consortium after setup: both checks must pass."""
    w = os.path.join(work, "dp")
    shutil.copytree(base, w)
    g = TG.Fed.__new__(TG.Fed)
    g.__dict__.update(fed.__dict__)
    g.srv, g.st, g.src = os.path.join(w, "cons"), [os.path.join(w, f"s{c}") for c in range(N)], {}
    for c in range(N):
        g.give(c, "r1")
    a = [g.announce(c, 1) for c in range(N)]
    e = [g.encrypt(c, 1, dp=1) for c in range(N)]
    d = [g.decshare(c, 1) for c in range(N)]
    p = [g.apply(c, 1, holdout=False) for c in range(N)]
    return {"all_applied": TG.every(a + e + d + p, good=True), "sum_check": sum_lines(p),
            "count_check_passed": all("count check" in (m or "") for _, m, _ in p), "messages": TG.msgs(p)}


def cost(fed):
    """In-process time of the sum check at clinic 1 on its applied R1 model (the decrypted sum)."""
    cons = json.load(open(os.path.join(fed.srv, "consortium.json")))
    metas = [hf.load_update(os.path.join(fed.srv, f"upd_{c}_r1.npz"))[1] for c in range(fed.N)]
    m = np.load(os.path.join(fed.st[1], "model.npz"))
    v = pack(m["G"], m["C"])
    ns = argparse.Namespace(dir=fed.srv, state=tempfile.mkdtemp(prefix="sumcost_"))
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        CT._sum_check(ns, cons, v, metas, 1)
        ts.append(time.perf_counter() - t0)
    shutil.rmtree(ns.state, ignore_errors=True)
    return {"sum_check_s_max": max(ts), "sum_check_s": ts}


def run(flag, seed, N, pq, port=None):
    parts, K = TG.split(flag, seed, N)
    work = tempfile.mkdtemp(prefix="sumchk_")
    fed = TG.Fed(work, flag, parts, K, N, pq, port)
    res = {"dataset": flag, "seed": seed, "clinics": N, "pq": pq, "K": K, "browser": fed.browser, "boost": BOOST}
    try:
        fed.setup()
        base = os.path.join(work, "base")
        if not fed.browser:
            shutil.copytree(fed.srv, os.path.join(base, "cons"))
            for c in range(N):
                shutil.copytree(fed.st[c], os.path.join(base, f"s{c}"))
        # ------------------------------------------------------------------ R1 honest (E1)
        for c in range(N):
            fed.give(c, "r1")
        a = [fed.announce(c, 1) for c in range(N)]
        e = [fed.encrypt(c, 1) for c in range(N)]
        d = [fed.decshare(c, 1) for c in range(N)]
        p = [fed.apply(c, 1) for c in range(N)]
        truth = [TG.stats_of(parts[(c, "r1")][1], parts[(c, "r1")][2], K) for c in range(N)]
        if fed.browser:
            truth[0] = TG.unpack(np.frombuffer(fed.memory()["own_round_1.f64"], dtype=np.float64), TG.D, K)
        Gt, Ct = sum(t[0] for t in truth), sum(t[1] for t in truth)
        Gn, Cn = fed.model(1)
        e1 = {"steps_ok": TG.every(a + e + d + p, good=True),
              "rel_err_vs_plaintext_clinic1": float(np.linalg.norm(pack(Gn, Cn) - pack(Gt, Ct))
                                                    / np.linalg.norm(pack(Gt, Ct))),
              "sum_check": sum_lines(p), "messages": TG.msgs(p)}
        e1["sum_check_passed_everywhere"] = e1["steps_ok"] and all(s is not None and s.get("ok", True)
                                                                   for s in e1["sum_check"])
        res["E1"] = e1
        if not fed.browser:
            res["E3_native"] = cost(fed)
            res["E1_dp"] = dp_round(work, base, fed, N)
        else:
            res["E3_browser_ms"] = p[0][2].get("sum_check_ms") if isinstance(p[0][2], dict) else None
        # ------------------------------------------------------------------ R2 boosted (E2)
        for c in range(N):
            fed.give(c, "r2")
        a = [fed.announce(c, 2) for c in range(N)]
        e = [fed.encrypt(c, 2) for c in range(N - 1)] + [boosted_encrypt(fed, N - 1, 2)]
        d = [fed.decshare(c, 2) for c in range(N)]
        p = [fed.apply(c, 2, holdout=False) for c in range(N - 1)]
        blocked = [os.path.exists(os.path.join(fed.st[c], "blocked.json")) for c in range(N - 1)
                   if not (fed.browser and c == 0)]
        if fed.browser:
            blocked.insert(0, "blocked.json" in fed.memory())
        for c in range(N - 1):
            fed.give(c, "r3")
        e3 = [fed.encrypt(c, 3, anns=False) for c in range(N - 1)]
        d3 = [fed.decshare(c, 3, [f"upd_{q}_r2.npz" for q in range(N)]) for c in range(N - 1)]
        detail = []
        for c in range(N - 1):
            if fed.browser and c == 0:
                bj = fed.memory().get("blocked.json")
                detail.append({"clinic": 0, "blocked": json.loads(bj) if bj else None})
            else:
                bj = os.path.join(fed.st[c], "blocked.json")
                detail.append({"clinic": c, "blocked": json.load(open(bj)) if os.path.exists(bj) else None})
        res["E2"] = {"before_apply_ok": TG.every(a + e + d, good=True),
                     "all_refused": TG.every(p, "inflated C"), "count_check_passed": all("count check" in (m or "")
                                                                                     for _, m, _ in p
                                                                                     if not fed.browser),
                     "all_blocked": all(blocked), "later_refused": TG.every(e3 + d3, "blocked"),
                     "detail": detail, "messages": TG.msgs(p), "later_messages": TG.msgs(e3 + d3),
                     "failed_before_apply": [m[-300:] for g, m, _ in a + e + d if not g]}
        if fed.browser:
            res["browser_steps"] = fed.steps
    finally:
        fed.close()
        shutil.rmtree(work, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="dataset:seed:clinics:pq")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--port", type=int, default=8851)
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
