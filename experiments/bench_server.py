#!/usr/bin/env python3
"""Load test of the CKKS aggregation server (no secret key on the server).

    1. Environment: Python/NumPy/TenSEAL versions, CPU, cores, memory.
    2. Micro-benchmarks of single-ciphertext operations.
    3. Full aggregation rounds for n clinics (default 3, 5, 10, 20, 50): server
       time (mean, median, 95th percentile), phase shares, throughput, data
       volume, memory, error, client-side encryption and decryption.
    4. Cross-check against core/crypto.py (Aggregator) with 3 clinics.

Parameters come from core/config.py.

    python experiments/bench_server.py --clients 3 5 10 --reps 20
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from contextlib import contextmanager

import numpy as np
import tenseal as ts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import psutil
except ImportError:
    psutil = None


def project_params():
    from core.config import ExperimentConfig
    cfg = ExperimentConfig()
    return {"source": "core/config.py",
            "poly_modulus_degree": int(cfg.ckks.poly_modulus_degree),
            "coeff_mod_bit_sizes": [int(x) for x in cfg.ckks.coeff_mod_bit_sizes],
            "scale_bits": int(cfg.ckks.scale_bits),
            "pool_floats": int(cfg.pool.total_floats)}


def make_contexts(P):
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=P["poly_modulus_degree"],
                     coeff_mod_bit_sizes=P["coeff_mod_bit_sizes"])
    ctx.global_scale = 2 ** P["scale_bits"]
    pub = ctx.copy()
    pub.make_context_public()
    server_ctx = ts.context_from(pub.serialize())
    return ctx, server_ctx


def rss_mb():
    return psutil.Process().memory_info().rss / 2 ** 20 if psutil else float("nan")


def cpu_name():
    if platform.system() == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def ct_memory_mb(n_ct, P):
    """Ciphertexts in memory: 2 polynomials x N x (moduli - 1) x 8 bytes."""
    return n_ct * 2 * P["poly_modulus_degree"] * (len(P["coeff_mod_bit_sizes"]) - 1) * 8 / 2 ** 20


def summary(xs):
    xs = np.asarray(xs, dtype=float)
    return {"mean": float(xs.mean()), "std": float(xs.std()),
            "p50": float(np.percentile(xs, 50)), "p95": float(np.percentile(xs, 95)),
            "min": float(xs.min()), "max": float(xs.max())}


def client_encrypt(ctx, vec, slots):
    return [ts.ckks_vector(ctx, vec[i:i + slots].tolist()).serialize()
            for i in range(0, len(vec), slots)]


def server_round(server_ctx, all_blobs, mem=None):
    """One server round with per-phase timings in ms."""
    n = len(all_blobs)
    m0 = rss_mb()
    t0 = time.perf_counter()
    cts = [[ts.ckks_vector_from(server_ctx, b) for b in blobs] for blobs in all_blobs]
    t1 = time.perf_counter()
    if mem is not None:
        mem["server_rss_delta_mb"] = rss_mb() - m0
    acc = cts[0]
    for c in cts[1:]:
        acc = [a + x for a, x in zip(acc, c)]
    t2 = time.perf_counter()
    acc = [a * (1.0 / n) for a in acc]
    t3 = time.perf_counter()
    out = [a.serialize() for a in acc]
    t4 = time.perf_counter()
    ph = {"deserialize": t1 - t0, "add": t2 - t1, "scale": t3 - t2,
          "serialize": t4 - t3, "total": t4 - t0}
    return out, {k: v * 1000 for k, v in ph.items()}


def client_decrypt(ctx, blobs, length):
    vals = []
    for b in blobs:
        vals.extend(ts.ckks_vector_from(ctx, b).decrypt())
    return np.array(vals[:length])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", type=int, nargs="+", default=[3, 5, 10, 20, 50])
    ap.add_argument("--reps", type=int, default=30, help="rounds per point")
    ap.add_argument("--micro-reps", type=int, default=30)
    ap.add_argument("--cpu-warmup", type=float, default=5.0,
                    help="seconds of CPU warm-up before measuring")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join("results", "bench_server"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    P = project_params()
    slots = P["poly_modulus_degree"] // 2
    ctx, sctx = make_contexts(P)
    R = {"params": P, "env": {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu_name(),
        "cores_logical": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1) if psutil else None,
        "python": platform.python_version(), "numpy": np.__version__,
        "tenseal": ts.__version__}}

    print("=" * 78)
    print(" LOAD TEST OF THE AGGREGATION SERVER (CKKS, no secret key on the server)")
    print("=" * 78)
    for k, v in R["env"].items():
        print(f"  {k:<14} {v}")
    print(f"  parameters    N={P['poly_modulus_degree']}, moduli={P['coeff_mod_bit_sizes']}, "
          f"scale 2^{P['scale_bits']}, pool {P['pool_floats']} values")
    print(f"  server holds secret key: {sctx.has_secret_key()}")

    # Bring the CPU to its sustained clock first; otherwise the first points are
    # measured at a lower frequency than the last ones.
    v = rng.normal(0, 0.01, slots)
    warm_blobs = [client_encrypt(ctx, rng.normal(0, 0.01, P["pool_floats"]), slots) for _ in range(10)]
    t_end = time.perf_counter() + a.cpu_warmup
    n_warm = 0
    while time.perf_counter() < t_end:
        server_round(sctx, warm_blobs)
        n_warm += 1
    R["cpu_warmup_s"] = a.cpu_warmup
    print(f"\n0. CPU WARM-UP: {a.cpu_warmup:g} s ({n_warm} rounds, not counted)")

    m = {k: [] for k in ["encrypt", "serialize", "deserialize", "add", "scale", "decrypt"]}

    @contextmanager
    def clock(name):
        t = time.perf_counter()
        yield
        m[name].append(time.perf_counter() - t)

    for _ in range(a.micro_reps):
        with clock("encrypt"):
            c = ts.ckks_vector(ctx, v.tolist())
        with clock("serialize"):
            b = c.serialize()
        with clock("deserialize"):
            s = ts.ckks_vector_from(sctx, b)
        with clock("add"):
            s2 = s + s
        with clock("scale"):
            s3 = s2 * 0.5
        b_after = s3.serialize()
        with clock("decrypt"):
            ts.ckks_vector_from(ctx, b_after).decrypt()
    R["micro_ms"] = {k: {kk: vv * 1000 for kk, vv in summary(x).items()} for k, x in m.items()}
    R["ciphertext_kb"] = {"fresh": len(b) / 1024, "after_aggregation": len(b_after) / 1024}
    print(f"\n1. SINGLE OPERATIONS (one ciphertext, {slots} values, {a.micro_reps} reps), ms")
    for k, s_ in R["micro_ms"].items():
        print(f"  {k:<12} mean {s_['mean']:7.3f}   median {s_['p50']:7.3f}   p95 {s_['p95']:7.3f}")
    print(f"  ciphertext size: {R['ciphertext_kb']['fresh']:.1f} KB fresh, "
          f"{R['ciphertext_kb']['after_aggregation']:.1f} KB after aggregation")

    # Timings drift within a process (CPU clock, SEAL memory pools), so every
    # repetition visits all points in random order.
    print(f"\n2. FULL AGGREGATION ROUND ({a.reps} reps per point, points interleaved in random "
          f"order, warm-up excluded)")
    data = {}
    for n in a.clients:
        updates = [rng.normal(0, 0.01, P["pool_floats"]) for _ in range(n)]
        t = time.perf_counter()
        blobs = [client_encrypt(ctx, u, slots) for u in updates]
        enc_per_client = (time.perf_counter() - t) / n * 1000
        mem = {}
        _, warm = server_round(sctx, blobs, mem)
        data[n] = {"updates": updates, "blobs": blobs, "enc": enc_per_client, "warm": warm,
                   "mem": mem, "phases": {k: [] for k in ["deserialize", "add", "scale", "serialize", "total"]}}

    from core.config import ExperimentConfig
    from core.crypto import Aggregator, CommStats
    agg = Aggregator(ExperimentConfig(), mode="ckks")
    ups = [rng.normal(0, 0.01, P["pool_floats"]) for _ in range(3)]
    agg.aggregate(ups)
    per = {"aggregate": [], "encrypt": [], "decrypt": []}

    points = list(a.clients) + ["project"]
    order_rng = np.random.default_rng(a.seed + 1)
    outs = {}
    for _ in range(a.reps):
        for pt in order_rng.permutation(len(points)):
            pt = points[pt]
            if pt == "project":
                agg.stats = CommStats()
                res = agg.aggregate(ups)
                s_ = agg.stats.summary()
                for k in per:
                    per[k].append(s_[f"{k}_ms_per_round"])
            else:
                outs[pt], ph = server_round(sctx, data[pt]["blobs"])
                for k in data[pt]["phases"]:
                    data[pt]["phases"][k].append(ph[k])

    print(f"  {'clients':>7} {'server ms: mean (median; p95)':>30} {'warm-up':>9} {'clients/s':>10} "
          f"{'in, MB':>8} {'server RAM, MB':>16} {'error':>10}")
    R["macro"] = {}
    for n in a.clients:
        d, out = data[n], outs[n]
        t = time.perf_counter()
        avg = client_decrypt(ctx, out, P["pool_floats"])
        dec_ms = (time.perf_counter() - t) * 1000
        err = float(np.abs(avg - np.mean(d["updates"], axis=0)).max())
        tot = summary(d["phases"]["total"])
        share = {k: statistics.mean(d["phases"][k]) / tot["mean"]
                 for k in ["deserialize", "add", "scale", "serialize"]}
        n_ct = sum(len(bl) for bl in d["blobs"])
        mem_calc = ct_memory_mb(n_ct, P)
        R["macro"][n] = {"server_ms": tot, "warmup_ms": d["warm"]["total"],
                         "phase_share": share, "clients_per_s": n / (tot["mean"] / 1000),
                         "in_mb": sum(len(x) for bl in d["blobs"] for x in bl) / 2 ** 20,
                         "out_mb_per_client": sum(len(x) for x in out) / 2 ** 20,
                         "encrypt_ms_per_client": d["enc"], "decrypt_ms_per_client": dec_ms,
                         "ciphertexts": n_ct,
                         "server_rss_delta_mb": d["mem"].get("server_rss_delta_mb", float("nan")),
                         "server_ct_memory_mb_calc": mem_calc, "max_error": err}
        mem_s = (f"{mem_calc:.1f} (meas. {d['mem']['server_rss_delta_mb']:.1f})"
                 if psutil else f"{mem_calc:.1f}")
        print(f"  {n:>7} {tot['mean']:>10.1f} ({tot['p50']:.1f}; {tot['p95']:.1f}){'':>3} "
              f"{d['warm']['total']:>9.1f} {n / (tot['mean'] / 1000):>10.0f} "
              f"{R['macro'][n]['in_mb']:>8.2f} {mem_s:>16} {err:>10.1e}")

    print("\n  Phase shares of the server time:")
    print(f"  {'clients':>7} {'deserialize':>12} {'add':>7} {'x 1/n':>7} {'serialize':>10}")
    for n, r in R["macro"].items():
        s_ = r["phase_share"]
        print(f"  {n:>7} {s_['deserialize']:>12.0%} {s_['add']:>7.0%} {s_['scale']:>7.0%} {s_['serialize']:>10.0%}")
    any_n = next(iter(R["macro"].values()))
    print(f"\n  per clinic: encryption ~{any_n['encrypt_ms_per_client']:.1f} ms, "
          f"decryption ~{any_n['decrypt_ms_per_client']:.1f} ms, "
          f"downloads {any_n['out_mb_per_client']:.2f} MB")
    print("  The server is single-threaded and processes clinics sequentially.")

    print("\n3. CROSS-CHECK WITH core/crypto.py (3 clinics, interleaved with block 2)")
    err = float(np.abs(res - np.mean(ups, axis=0)).max())
    R["project_check"] = {"backend": agg.backend_name(), "max_error": err, "reps": a.reps,
                          "server_has_secret_key": bool(agg.server_has_secret_key()),
                          "aggregate_ms": summary(per["aggregate"]),
                          "encrypt_ms_all_clients": summary(per["encrypt"]),
                          "decrypt_ms_one_client": summary(per["decrypt"])}
    pc = R["project_check"]
    here = R["macro"].get(3, {}).get("server_ms", {})
    print(f"  backend {pc['backend']}, server holds key: {pc['server_has_secret_key']}, "
          f"error {pc['max_error']:.1e}")
    print(f"  server (core/crypto.py): median {pc['aggregate_ms']['p50']:.1f} ms, "
          f"p95 {pc['aggregate_ms']['p95']:.1f} ms; this script with 3 clinics: median "
          f"{here.get('p50', float('nan')):.1f} ms, p95 {here.get('p95', float('nan')):.1f} ms")
    print(f"  encryption by all 3 clinics: median {pc['encrypt_ms_all_clients']['p50']:.1f} ms; "
          f"decryption by one clinic (3 ciphertexts): median {pc['decrypt_ms_one_client']['p50']:.1f} ms")

    jpath = os.path.join(a.out, "bench_server.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False, default=str)
    E = R["env"]
    lines = ["# Aggregation server load test", "",
             f"Machine: {E['os']}, {E['cpu']}, {E['cores_logical']} logical cores, {E['ram_gb']} GB RAM; "
             f"Python {E['python']}, NumPy {E['numpy']}, TenSEAL {E['tenseal']}. "
             f"CKKS: N = {P['poly_modulus_degree']}, moduli {P['coeff_mod_bit_sizes']}, scale 2^{P['scale_bits']}; "
             f"pool of {P['pool_floats']} values = {-(-P['pool_floats'] // slots)} ciphertexts per clinic. "
             f"Server holds secret key: {sctx.has_secret_key()}. {a.reps} repetitions per point "
             f"(+1 warm-up, excluded), {a.cpu_warmup:g} s CPU warm-up, points interleaved in random order.", "",
             "## Single-ciphertext operations, ms", "",
             "| operation | mean | median | p95 |", "|---|---|---|---|"]
    names = {"encrypt": "encrypt (clinic)", "serialize": "serialize", "deserialize": "deserialize (server)",
             "add": "add (server)", "scale": "multiply by 1/n (server)", "decrypt": "decrypt (clinic)"}
    for k, s_ in R["micro_ms"].items():
        lines.append(f"| {names.get(k, k)} | {s_['mean']:.3f} | {s_['p50']:.3f} | {s_['p95']:.3f} |")
    lines += ["", f"Ciphertext size: {R['ciphertext_kb']['fresh']:.1f} KB fresh, "
              f"{R['ciphertext_kb']['after_aggregation']:.1f} KB after aggregation.", "",
              "## Full aggregation round on the server", "",
              "| clinics | server ms: mean (median; p95) | warm-up, ms | clinics/s | in, MB | "
              "server RAM (computed), MB | error |", "|---|---|---|---|---|---|---|"]
    for n, r in R["macro"].items():
        s_ = r["server_ms"]
        lines.append(f"| {n} | {s_['mean']:.1f} ({s_['p50']:.1f}; {s_['p95']:.1f}) | {r['warmup_ms']:.1f} | "
                     f"{r['clients_per_s']:.0f} | {r['in_mb']:.2f} | {r['server_ct_memory_mb_calc']:.1f} | "
                     f"{r['max_error']:.1e} |")
    lines += ["", "## Phase shares of the server time", "",
              "| clinics | deserialize | add | multiply by 1/n | serialize |", "|---|---|---|---|---|"]
    for n, r in R["macro"].items():
        s_ = r["phase_share"]
        lines.append(f"| {n} | {s_['deserialize']:.0%} | {s_['add']:.0%} | {s_['scale']:.0%} | {s_['serialize']:.0%} |")
    lines += ["", f"Per clinic: encryption ~{any_n['encrypt_ms_per_client']:.1f} ms, decryption ~"
              f"{any_n['decrypt_ms_per_client']:.1f} ms, upload "
              f"{any_n['in_mb'] / next(iter(R['macro'])):.2f} MB, download {any_n['out_mb_per_client']:.2f} MB."]
    lines += ["", f"Cross-check with `core/crypto.py` (3 clinics, {pc['reps']} reps, median): backend "
              f"{pc['backend']}, server holds key {pc['server_has_secret_key']}, server "
              f"{pc['aggregate_ms']['p50']:.1f} ms/round (p95: {pc['aggregate_ms']['p95']:.1f}), encryption "
              f"by all clinics {pc['encrypt_ms_all_clients']['p50']:.1f} ms, decryption by one clinic "
              f"{pc['decrypt_ms_one_client']['p50']:.1f} ms, error {pc['max_error']:.1e}."]
    with open(os.path.join(a.out, "bench_server.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n  saved: {jpath} and bench_server.md")


if __name__ == "__main__":
    main()
