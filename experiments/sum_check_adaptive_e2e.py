"""End to end (sum_check amendment 3, V3): a clinic that forges an indefinite G next to a two-fold C with shifted
labels is refused by every honest clinic of apps/clinic_tool.py and of the browser clinic app, which block.

One run: N clinics (clinic 0 natively, or in headless Edge with --browser) of experiments/tool_guard_check.py
(federation and split imported unchanged).
    R1  honest: announce, encrypt, decshare, apply (no hold-out rule): the sum check passes everywhere
    R2  clinic N-1 sends G' = G_a + n_a (P/r - Q/(d-r)) and 2 x C_a(labels shifted), declared 150, through clinic_tool's
        own encrypt with client_stats replaced; the others 150 honest images; apply at the honest clinics: refused
        ("not positive semidefinite"), blocked; then R3 encrypt and decshare refused

    FCL_PROFILE=v2 python experiments/sum_check_adaptive_e2e.py --runs pathmnist:801:3:1 --out ...
    FCL_PROFILE=v2 python experiments/sum_check_adaptive_e2e.py --browser --runs bloodmnist:805:3:0 --out ...
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "apps"))

import sum_check_e2e as SE  # noqa: E402,I001
import tool_guard_check as TG  # noqa: E402

# clinic_tool's own encrypt with client_stats replaced: an indefinite G of the true trace and 2 x C of shifted labels
FORGED = ("import sys; sys.path.insert(0, sys.argv[1]); import numpy as np; import clinic_tool as CT\n"
          "f = CT.client_stats\n"
          "def forged(F, y, K):\n"
          "    G, _ = f(F, y, K); C = 2.0 * f(F, (y + 1) % K, K)[1]\n"
          "    U, s, _ = np.linalg.svd(C, full_matrices=False); U = U[:, s > 1e-9 * s.max()]; r = U.shape[1]\n"
          "    P = U @ U.T; d = G.shape[0]; n = np.trace(G)\n"
          "    return G + n * (P / r - (np.eye(d) - P) / (d - r)), C\n"
          "CT.client_stats = forged; sys.argv = ['clinic_tool.py'] + sys.argv[2:]; CT.main()")


def forged_encrypt(fed, c, r):
    args = ["encrypt", "--dir", fed.srv, "--state", fed.st[c], *fed._src(c), "--out",
            os.path.join(fed.srv, f"upd_{c}_r{r}.npz"), "--announcements",
            *[os.path.join(fed.srv, f"ann_{q}_r{r}.json") for q in range(fed.N)]]
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", FORGED, os.path.join(ROOT, "apps"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return p.returncode == 0, p.stdout + p.stderr, {"s": time.perf_counter() - t0}


def run(flag, seed, N, pq, port=None):
    parts, K = TG.split(flag, seed, N)
    work = tempfile.mkdtemp(prefix="sumadapt_")
    fed = TG.Fed(work, flag, parts, K, N, pq, port)
    res = {"dataset": flag, "seed": seed, "clinics": N, "pq": pq, "K": K, "browser": fed.browser}
    try:
        fed.setup()
        for c in range(N):
            fed.give(c, "r1")
        a = [fed.announce(c, 1) for c in range(N)]
        e = [fed.encrypt(c, 1) for c in range(N)]
        d = [fed.decshare(c, 1) for c in range(N)]
        p = [fed.apply(c, 1, holdout=False) for c in range(N)]
        sl = SE.sum_lines(p)
        res["R1"] = {"steps_ok": TG.every(a + e + d + p, good=True), "sum_check": sl,
                     "sum_check_passed_everywhere": all(s is not None and s.get("ok", True) for s in sl),
                     "messages": TG.msgs(p)}
        for c in range(N):
            fed.give(c, "r2")
        a = [fed.announce(c, 2) for c in range(N)]
        e = [fed.encrypt(c, 2) for c in range(N - 1)] + [forged_encrypt(fed, N - 1, 2)]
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
        res["R2"] = {"before_apply_ok": TG.every(a + e + d, good=True),
                     "all_refused_psd": TG.every(p, "not positive semidefinite"),
                     "all_blocked": all(blocked), "later_refused": TG.every(e3 + d3, "blocked"),
                     "detail": detail, "messages": TG.msgs(p), "later_messages": TG.msgs(e3 + d3),
                     "failed_before_apply": [m[-300:] for g, m, _ in a + e + d if not g]}
        res["V3"] = bool(res["R1"]["steps_ok"] and res["R1"]["sum_check_passed_everywhere"]
                         and res["R2"]["before_apply_ok"] and res["R2"]["all_refused_psd"]
                         and res["R2"]["all_blocked"] and res["R2"]["later_refused"])
    finally:
        fed.close()
        shutil.rmtree(work, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="dataset:seed:clinics:pq")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--port", type=int, default=8871)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"native": [], "browser": []}
    for i, spec in enumerate(a.runs):
        flag, seed, n, pq = spec.split(":")
        t0 = time.time()
        r = run(flag, int(seed), int(n), bool(int(pq)), port=(a.port + 4 * i) if a.browser else None)
        r["wall_s"] = time.time() - t0
        res["browser" if a.browser else "native"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("R1",)}, default=str)[:2500], flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
