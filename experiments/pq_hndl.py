"""Harvest now, decrypt later (HNDL) against threshold-CKKS aggregation, and a hybrid ML-KEM defence.

CKKS rests on Ring-LWE, so the encrypted updates themselves are believed to resist a quantum computer. The
consortium of mhe, however, moves three secrets through the server's folder under classical X25519 only:

  * the Shamir shares of the secret key (t-of-N schemes, `mhe tsharegen`), sealed for their recipient;
  * the decryption shares, sealed for every clinic (`mhe decshare -seal`);
  * the seeds of the pairwise masks (`mhe_pairmask`), from the X25519 secret of each pair.

An attacker who records the folder today and can later compute X25519 private keys from the recorded public keys
(Shor's algorithm on a large quantum computer) needs nothing else. Here that future capability is simulated by
handing the attacker the clinics' X25519 private keys - and nothing more: no CKKS key share, no Ed25519 key, no
ML-KEM key. The attacker then works on the recorded folder alone:

  sums     opens the sealed decryption shares with ONE clinic's X25519 key and decrypts the sum of every round;
  updates  (t < N) opens the Shamir shares addressed to t clinics, rebuilds their key shares, removes the
           X25519 pairwise masks of a clinic's recorded update and decrypts that single update.

The defence (`mhe/pq`, hybrid X25519 + ML-KEM-768, FIPS 203): every Shamir share and decryption share is sealed
under a key that needs both shared secrets, and a second layer of pairwise masks comes from ML-KEM pair secrets.
The same attacker is run against it, and the cost is measured. Nothing in mhe, pairmask or clinic_tool changes.

    python experiments/pq_hndl.py --dev                 # small check, OrganA, seed 0, N = 3
    python experiments/pq_hndl.py --part run            # the pre-specified grid (see the protocol)
    python experiments/pq_hndl.py --part stats
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, pack  # noqa: E402

OUT = os.path.join(ROOT, "results", "deep_prompts")
FLAG = "organamnist"
N_IMG = 150                       # images per clinic (statistics of a task)
GRID = [(3, 2), (5, 3), (10, 6), (3, 3), (5, 5), (10, 10)]     # (N, t): majority thresholds and N-of-N
SEEDS = [361, 362]
LOG_SCALE, LOG_SMUDGE = 100, 64


def _pq(*args):
    return mhe.run_helper("pq", *args)


def _timed(fn, *args):
    t0 = time.perf_counter()
    fn(*args)
    return time.perf_counter() - t0


def _try(fn, *args):
    """Runs an attack step; returns (ok, message)."""
    try:
        fn(*args)
        return True, ""
    except RuntimeError as e:
        return False, str(e).splitlines()[0][:200]


def _vectors(seed, N):
    import gram_tracing as GT
    F, y = GT.features(FLAG)
    K = int(y.max()) + 1
    idx = np.random.default_rng([seed, N]).permutation(len(y))[:N * N_IMG].reshape(N, N_IMG)
    vs = []
    for i in range(N):
        G, C = client_stats(feature_map(F[idx[i]]), y[idx[i]], K)
        vs.append(np.concatenate([pack(G, C), np.bincount(y[idx[i]], minlength=K).astype(float)]))
    return vs


def _rel(a, b):
    return float(np.abs(a - b).max() / max(1e-12, np.abs(b).max()))


def run_one(N, t, pq, seed, work, vs=None):
    """One consortium and one round, honest; then the HNDL attacker on the recorded folder."""
    srv = os.path.join(work, "server")             # everything the server relays (and can record)
    st = [os.path.join(work, f"s{i}") for i in range(N)]
    priv = [os.path.join(work, f"p{i}") for i in range(N)]     # private working copies of each clinic
    for p in priv:
        os.makedirs(p)
    cost = {"pq_keygen_s": 0.0, "pq_pair_s": 0.0, "pq_tseal_s": 0.0, "pq_topen_s": 0.0, "pq_dseal_s": 0.0,
            "pq_dopen_s": 0.0, "pq_mask_s": 0.0, "x_mask_s": 0.0}
    mhe.run("setup", "-dir", srv, "-parties", N, "-threshold", t, "-logscale", LOG_SCALE, "-logsmudge", LOG_SMUDGE)
    for i in range(N):
        mhe.run("keyshare", "-dir", srv, "-state", st[i], "-party", i)
    mhe.run("combinekeys", "-dir", srv)
    for i in range(N):
        mhe.run("signkey", "-dir", srv, "-state", st[i], "-party", i)
    for i in range(N):
        mhe.run("pin", "-dir", srv, "-state", st[i], "-trust-dir")
    if pq:
        for i in range(N):
            cost["pq_keygen_s"] += _timed(_pq, "keygen", "-dir", srv, "-state", st[i])
        for i in range(N):
            cost["pq_pair_s"] += _timed(_pq, "pairgen", "-dir", srv, "-state", st[i])
        for i in range(N):
            cost["pq_pair_s"] += _timed(_pq, "pairopen", "-dir", srv, "-state", st[i])
    shutil.copy(os.path.join(srv, "mhe_params.json"), work)
    if t < N:
        for i in range(N):
            mhe.run("tsharegen", "-dir", srv, "-state", st[i])
        if pq:       # the X25519-sealed share is sealed again (hybrid) and only the outer file is published
            for i in range(N):
                for j in range(N):
                    f = os.path.join(srv, f"mhe_tshare_{i}_to_{j}.bin")
                    cost["pq_tseal_s"] += _timed(_pq, "hseal", "-dir", srv, "-state", st[i], "-to", j,
                                                "-in", f, "-out", f + ".pq")
                    os.remove(f)
        for j in range(N):
            shutil.copy(os.path.join(srv, "mhe_params.json"), priv[j])
            for i in range(N):
                f = f"mhe_tshare_{i}_to_{j}.bin"
                if pq:
                    cost["pq_topen_s"] += _timed(_pq, "hopen", "-state", st[j], "-in", os.path.join(srv, f + ".pq"),
                                                "-out", os.path.join(priv[j], f))
                else:
                    shutil.copy(os.path.join(srv, f), priv[j])
            mhe.run("tsharecombine", "-dir", priv[j], "-state", st[j])
    # one round: every clinic encrypts its statistics, masks them (X25519 layer; with pq also the ML-KEM layer)
    vs = _vectors(seed, N) if vs is None else vs
    ups = []
    for i in range(N):
        v = os.path.join(priv[i], "v.f64")
        mhe.write_vec(v, vs[i])
        c = os.path.join(priv[i], "u.ct")
        mhe.run("encrypt", "-dir", srv, "-in", v, "-out", c)
        cost["x_mask_s"] += _timed(mhe.run_helper, "pairmask", "-dir", srv, "-state", st[i], "-round", 1,
                                   "-in", c, "-out", c)
        if pq:
            cost["pq_mask_s"] += _timed(_pq, "mask", "-dir", srv, "-state", st[i], "-round", 1, "-in", c, "-out", c)
        ups.append(os.path.join(srv, f"u{i}.ct"))
        shutil.copy(c, ups[-1])
    mhe.run("add", "-dir", srv, "-out", os.path.join(srv, "sum.ct"), *ups)
    act = list(range(t))
    extra = ["-active", ",".join(map(str, act))] if t < N else []
    shares = []
    for i in act:
        if pq:
            plain = os.path.join(priv[i], "share.bin")
            mhe.run("decshare", "-dir", srv, "-state", st[i], "-in", os.path.join(srv, "sum.ct"), "-out", plain,
                    *extra)
            shares.append(os.path.join(srv, f"share{i}.pq"))
            cost["pq_dseal_s"] += _timed(_pq, "hseal", "-dir", srv, "-state", st[i], "-to", "all", "-in", plain,
                                        "-out", shares[-1])
        else:
            shares.append(os.path.join(srv, f"share{i}.bin"))
            mhe.run("decshare", "-dir", srv, "-state", st[i], "-in", os.path.join(srv, "sum.ct"),
                    "-out", shares[-1], "-seal", *extra)
    out = os.path.join(priv[0], "sum.f64")
    if pq:
        opened = []
        for k, s in enumerate(shares):
            opened.append(os.path.join(priv[0], f"sh{k}.bin"))
            cost["pq_dopen_s"] += _timed(_pq, "hopen", "-state", st[0], "-in", s, "-out", opened[-1])
        mhe.run("combinedec", "-dir", srv, "-in", os.path.join(srv, "sum.ct"), "-out", out, *opened)
    else:
        mhe.run("combinedec", "-dir", srv, "-state", st[0], "-in", os.path.join(srv, "sum.ct"), "-out", out, *shares)
    total = np.sum(vs, axis=0)
    honest_err = _rel(mhe.read_vec(out)[:len(total)], total)
    sizes = {"update_bytes": os.path.getsize(ups[0]), "share_file_bytes": os.path.getsize(shares[0])}
    if t < N:
        sizes["tshare_file_bytes"] = os.path.getsize(os.path.join(
            srv, "mhe_tshare_0_to_1.bin" + (".pq" if pq else "")))
    res = {"N": N, "t": t, "pq": pq, "seed": seed, "honest_rel_err": honest_err, "cost": cost, "sizes": sizes}
    res.update(attack(srv, os.path.join(work, "a"), N, t, pq, vs, st))
    if t < N:
        res["colluders_attack"] = colluders(srv, os.path.join(work, "c"), N, t, pq, vs, st)
    if pq:        # control: if ML-KEM were broken as well, the same steps must succeed
        res["control_full_break"] = attack(srv, os.path.join(work, "f"), N, t, pq, vs, st, kem=True)
    return res


def _fake_states(rec, work, N, st, pq, kem):
    """The attacker's stand-ins for the clinics: X25519 private keys (the simulated quantum break) and public pins;
    with kem=True also the ML-KEM keys and pair secrets (control: both legs of the hybrid broken)."""
    fake = [os.path.join(work, f"atk{i}") for i in range(N)]
    pins = {str(q): open(os.path.join(rec, f"mhe_sig_{q}.pub"), "rb").read().hex() for q in range(N)}
    for i in range(N):
        os.makedirs(fake[i])
        with open(os.path.join(fake[i], "mhe_party.txt"), "w") as f:
            f.write(str(i))
        shutil.copy(os.path.join(st[i], "mhe_box.key"), fake[i])
        with open(os.path.join(fake[i], "mhe_pins.json"), "w") as f:
            json.dump(pins, f)
        if pq and kem:
            shutil.copy(os.path.join(st[i], "mhe_pq.key"), fake[i])
        elif pq:   # no ML-KEM key: the attacker tries one of its own (ML-KEM decapsulation then fails implicitly)
            with open(os.path.join(fake[i], "mhe_pq.key"), "wb") as f:
                f.write(os.urandom(64))
    if pq and kem:            # pair secrets from the recorded encapsulations (both directions)
        for i in range(N):
            _pq("pairopen", "-dir", rec, "-state", fake[i])
        for i in range(N):
            for j in range(i + 1, N):
                shutil.copy(os.path.join(fake[j], f"mhe_pqpair_{i}.key"), os.path.join(fake[i], f"mhe_pqpair_{j}.key"))
    return fake


def _unmask(rec, work, fake_v, u, tag, pq_layer):
    """u minus the masks of the clinic whose stand-in state is fake_v: masks = mask(u) - u."""
    cur = u
    layers = [("pairmask", lambda i, o: mhe.run_helper("pairmask", "-dir", rec, "-state", fake_v, "-round", 1,
                                                       "-in", i, "-out", o))]
    if pq_layer:
        layers.append(("pq", lambda i, o: _pq("mask", "-dir", rec, "-state", fake_v, "-round", 1, "-in", i, "-out", o)))
    for name, fn in layers:
        pm, mk, um = (os.path.join(work, f"{tag}_{name}_{x}.ct") for x in ("pm", "mk", "um"))
        fn(cur, pm)
        mhe.run_helper("cancel", "-dir", rec, "-own", pm, "-out", mk, cur)
        mhe.run_helper("cancel", "-dir", rec, "-own", cur, "-out", um, mk)
        cur = um
    return cur


def _decrypt_with(rec, work, ct, states, t, tag):
    shs = []
    for j, s in enumerate(states):
        shs.append(os.path.join(work, f"{tag}_sh{j}.bin"))
        mhe.run("decshare", "-dir", rec, "-state", s, "-in", ct, "-out", shs[-1],
                "-active", ",".join(map(str, range(t))))
    o = os.path.join(work, f"{tag}.f64")
    mhe.run("combinedec", "-dir", rec, "-in", ct, "-out", o, *shs)
    return mhe.read_vec(o)


def colluders(srv, work, N, t, pq, vs, st):
    """Clinics 0..t-1 collude (their real states, key shares included) and later break X25519: they remove the
    X25519 masks of the last clinic's recorded update and decrypt it. With pq the ML-KEM mask layer remains."""
    os.makedirs(work)
    rec = os.path.join(work, "recorded")
    shutil.copytree(srv, rec)
    fake = _fake_states(rec, work, N, st, pq, kem=False)
    v = N - 1
    um = _unmask(rec, work, fake[v], os.path.join(rec, f"u{v}.ct"), "col", pq_layer=False)
    x = _decrypt_with(rec, work, um, st[:t], t, "col")[:len(vs[v])]
    err = _rel(x, vs[v]) if np.all(np.isfinite(x)) else float("inf")
    return {"victim": v, "rel_err": err, "decrypted": bool(err <= 1e-6)}


def attack(srv, work, N, t, pq, vs, st, kem=False):
    """The HNDL attacker: the recorded folder `srv` and the clinics' X25519 private keys, nothing else
    (kem=True, a control: the ML-KEM keys as well)."""
    os.makedirs(work)
    rec = os.path.join(work, "recorded")
    shutil.copytree(srv, rec)
    fake = _fake_states(rec, work, N, st, pq, kem)
    out = {}
    # (1) the sum of the round, with ONE clinic's X25519 key
    total = np.sum(vs, axis=0)
    act = list(range(t))
    s_out = os.path.join(work, "atk_sum.f64")
    if pq:
        opened, ok, msg = [], True, ""
        for k in act:
            opened.append(os.path.join(work, f"atk_sh{k}.bin"))
            ok, msg = _try(_pq, "hopen", "-state", fake[N - 1], "-in", os.path.join(rec, f"share{k}.pq"),
                           "-out", opened[-1])
            if not ok:
                break
        if ok:
            ok, msg = _try(mhe.run, "combinedec", "-dir", rec, "-in", os.path.join(rec, "sum.ct"), "-out", s_out,
                           *opened)
    else:
        ok, msg = _try(mhe.run, "combinedec", "-dir", rec, "-state", fake[N - 1], "-in", os.path.join(rec, "sum.ct"),
                       "-out", s_out, *[os.path.join(rec, f"share{k}.bin") for k in act])
    err = _rel(mhe.read_vec(s_out)[:len(total)], total) if ok else None
    out["sum_attack"] = {"keys_used": 1, "decrypted": ok, "rel_err": err, "stopped_at": msg}
    # (2) t < N: the key shares of t clinics from the recorded Shamir shares, then every single update
    if t < N:
        pdir = [os.path.join(work, f"atkdir{j}") for j in range(t)]
        ok, msg = True, ""
        for j in range(t):
            os.makedirs(pdir[j])
            shutil.copy(os.path.join(rec, "mhe_params.json"), pdir[j])
            for i in range(N):
                f = f"mhe_tshare_{i}_to_{j}.bin"
                if pq:
                    ok, msg = _try(_pq, "hopen", "-state", fake[j], "-in", os.path.join(rec, f + ".pq"),
                                   "-out", os.path.join(pdir[j], f))
                    if not ok:
                        break
                else:
                    shutil.copy(os.path.join(rec, f), pdir[j])
            if not ok:
                break
            ok, msg = _try(mhe.run, "tsharecombine", "-dir", pdir[j], "-state", fake[j])
            if not ok:
                break
        errs = []
        if ok:
            for v in range(N):                        # every clinic's recorded update, its masks removed
                um = _unmask(rec, work, fake[v], os.path.join(rec, f"u{v}.ct"), f"atk{v}", pq_layer=pq and kem)
                errs.append(_rel(_decrypt_with(rec, work, um, fake[:t], t, f"atk_u{v}")[:len(vs[v])], vs[v]))
        out["update_attack"] = {"keys_used": N, "key_rebuilt": ok, "stopped_at": msg,
                                "rel_err_per_clinic": errs if ok else None}
    return out


def run_grid(seeds, grid, path):
    if not (mhe.available() and mhe.helper("pq") and mhe.helper("pairmask") and mhe.helper("cancel")):
        raise SystemExit("build mhe, pairmask, cancel (scripts/build_mhe.py) and pq (see protocol)")
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["N"], r["t"], r["pq"], r["seed"]) for r in res}
    for seed in seeds:
        for N, t in grid:
            for pq in (False, True):
                if (N, t, pq, seed) in done:
                    continue
                work = tempfile.mkdtemp(prefix="pqhndl_")
                t0 = time.perf_counter()
                try:
                    r = run_one(N, t, pq, seed, work)
                finally:
                    shutil.rmtree(work, ignore_errors=True)
                r["seconds"] = time.perf_counter() - t0
                res.append(r)
                ua = r.get("update_attack", {})
                print(f"N {N} t {t} pq {pq} seed {seed}: honest {r['honest_rel_err']:.1e}; sum attack "
                      f"{r['sum_attack']['decrypted']} ({r['sum_attack']['rel_err']}); update attack "
                      f"{ua.get('key_rebuilt')} {ua.get('rel_err_per_clinic') and max(ua['rel_err_per_clinic'])}; "
                      f"{r['seconds']:.0f} s", flush=True)
                with open(path, "w") as f:
                    json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["run", "stats"], default="run")
    ap.add_argument("--dev", action="store_true", help="small check: seed 0, N = 3, t 2 and 3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.dev:
        run_grid([0], [(3, 2), (3, 3)], a.out or os.path.join(tempfile.gettempdir(), "pq_hndl_dev.json"))
        return
    path = a.out or os.path.join(OUT, "pq_hndl_runs.json")
    if a.part == "run":
        run_grid(SEEDS, GRID, path)
    else:
        stats(path, os.path.join(OUT, "pq_hndl_stats.json"))


def _logqp(solve):
    """logQP that mhe setup chooses (aggregation; with -solve, the masked solve), read from its own output."""
    d = tempfile.mkdtemp(prefix="pq_params_")
    try:
        mhe.run("setup", "-dir", d, "-parties", 3, *(["-solve"] if solve else []))
        return json.load(open(os.path.join(d, "mhe_params.json")))["logQP"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


# HomomorphicEncryption.org security standard (Albrecht et al. 2018), n = 8192, ternary secret, 128 bits:
# largest log2 q, BKZ.sieve (classical, Table 1) and BKZ.qsieve ("post-quantum", Table 3)
HE_STD_8192 = {"classical": 218, "quantum": 202}


def stats(path, out=None):
    res = json.load(open(path))
    cls = [r for r in res if not r["pq"]]
    pqs = [r for r in res if r["pq"]]
    thr = [r for r in res if r["t"] < r["N"]]
    cthr, pthr = [r for r in thr if not r["pq"]], [r for r in thr if r["pq"]]
    ok_upd = lambda a: bool(a["key_rebuilt"]) and max(a["rel_err_per_clinic"]) <= 1e-6  # noqa: E731
    s = {"runs": len(res)}
    s["H1"] = {"runs": len(cls), "sum_decrypted": sum(r["sum_attack"]["decrypted"] and r["sum_attack"]["rel_err"]
                                                         <= 1e-6 for r in cls),
               "max_rel_err": max(r["sum_attack"]["rel_err"] or 1.0 for r in cls)}
    s["H1"]["supported"] = s["H1"]["sum_decrypted"] == len(cls) == 12
    s["H2"] = {"runs": len(cthr), "all_updates_decrypted": sum(ok_upd(r["update_attack"]) for r in cthr),
               "max_rel_err": max(max(r["update_attack"]["rel_err_per_clinic"] or [1.0]) for r in cthr)}
    s["H2"]["supported"] = s["H2"]["all_updates_decrypted"] == len(cthr) == 6
    s["H3"] = {"runs": len(cthr), "victim_decrypted": sum(r["colluders_attack"]["rel_err"] <= 1e-6 for r in cthr),
               "max_rel_err": max(r["colluders_attack"]["rel_err"] for r in cthr)}
    s["H3"]["supported"] = s["H3"]["victim_decrypted"] == len(cthr) == 6
    s["H4"] = {"runs": len(pqs), "sum_decrypted": sum(r["sum_attack"]["decrypted"] for r in pqs),
               "key_rebuilt": sum(bool(r["update_attack"]["key_rebuilt"]) for r in pthr),
               "colluders_min_rel_err": min(r["colluders_attack"]["rel_err"] for r in pthr)}
    s["H4"]["supported"] = (len(pqs) == 12 and len(pthr) == 6 and s["H4"]["sum_decrypted"] == 0 and
                            s["H4"]["key_rebuilt"] == 0 and s["H4"]["colluders_min_rel_err"] >= 1e6)
    ctl = [r["control_full_break"] for r in pqs]
    s["H5"] = {"runs": len(ctl), "sum_decrypted": sum(c["sum_attack"]["decrypted"] and c["sum_attack"]["rel_err"]
                                                         <= 1e-6 for c in ctl),
               "updates_decrypted": sum(ok_upd(c["update_attack"]) for c in ctl if "update_attack" in c)}
    s["H5"]["supported"] = s["H5"]["sum_decrypted"] == 12 and s["H5"]["updates_decrypted"] == 6
    s["H6"] = {"max_rel_err_pq": max(r["honest_rel_err"] for r in pqs),
               "max_rel_err_classical": max(r["honest_rel_err"] for r in cls)}
    s["H6"]["supported"] = s["H6"]["max_rel_err_pq"] <= 1e-6

    def round_s(r):           # per clinic and round: ML-KEM mask layer, hybrid seal of a share, opening t shares
        c, N, t = r["cost"], r["N"], r["t"]
        return c["pq_mask_s"] / N + c["pq_dseal_s"] / t + c["pq_dopen_s"]

    def setup_s(r):
        c, N = r["cost"], r["N"]
        return (c["pq_keygen_s"] + c["pq_pair_s"] + c["pq_tseal_s"] + c["pq_topen_s"]) / N

    byk = {(r["N"], r["t"], r["seed"]): r for r in cls}
    s["H7"] = {"round_s_per_clinic_max": max(round_s(r) for r in pqs),
               "setup_s_per_clinic_max": max(setup_s(r) for r in pqs),
               "x25519_mask_s_per_clinic_max": max(r["cost"]["x_mask_s"] / r["N"] for r in res),
               "update_size_equal": all(r["sizes"]["update_bytes"] == byk[(r["N"], r["t"], r["seed"])]["sizes"]
                                        ["update_bytes"] for r in pqs),
               "share_file_overhead_max": max(r["sizes"]["share_file_bytes"] / byk[(r["N"], r["t"], r["seed"])]
                                              ["sizes"]["share_file_bytes"] - 1 for r in pqs)}
    s["H7"]["supported"] = (s["H7"]["round_s_per_clinic_max"] <= 1.0 and s["H7"]["setup_s_per_clinic_max"] <= 5.0
                            and s["H7"]["update_size_equal"] and s["H7"]["share_file_overhead_max"] <= 1e-3)
    agg, sol = _logqp(False), _logqp(True)
    s["params"] = {"logQP_aggregation": agg, "logQP_masked_solve": sol, "he_standard_n8192_ternary": HE_STD_8192,
                   "aggregation_quantum_128": agg <= HE_STD_8192["quantum"],
                   "masked_solve_quantum_128": sol <= HE_STD_8192["quantum"]}
    print(json.dumps(s, indent=1))
    if out:
        with open(out, "w") as f:
            json.dump(s, f, indent=1)
    return s


if __name__ == "__main__":
    main()
