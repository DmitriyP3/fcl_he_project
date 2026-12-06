"""Ciphertext cancellation against threshold-CKKS aggregation, and pairwise masks as the defence.

Threshold HE lets nobody decrypt a single clinic's update, and signatures stop a server from substituting
ciphertexts. But RLWE ciphertexts are malleable: a deviating clinic that has seen the other clinics' ciphertexts
(in apps/clinic_tool.py every clinic reads all updates to check them; elsewhere a colluding server hands them
over) submits Enc(own) - sum of all honest ciphertexts except the victim's, signed with its own key. Every check
passes, the honest joint decryption runs, and the deviating clinic subtracts its own statistics: it holds the
victim's statistics alone, for any number of clinics N. Published threshold/multi-key HE aggregation claims that
a server colluding with up to N - 2 clients learns nothing about the others; this needs ONE deviating client.

Defence (mhe/pairmask, default in clinic_tool): before signing, every clinic adds a uniform polynomial of R_Q per
other clinic, from the X25519 secret of the pair (pinned keys), the round and the pair, with opposite signs at the
two ends. The honest sum is unchanged (masks cancel mod Q); any other combination decrypts to noise.

Parts
crypto  real threshold CKKS through apps/clinic_tool.py (FCL_PROFILE=v2, 384-d features), N clinics of n images,
        clinic 0 = victim, clinic N-1 = deviating; with and without pairwise masks. Records the relative error of
        the attacker's estimate of the victim's statistics, whether `apply` refuses, the largest decrypted value,
        the precision of an honest masked round and the time of pairmask per clinic.
leak    what the cancellation is worth to the attacker (plaintext sums: the crypto part shows that the decrypted
        result equals them to ~1e-9). Victim = clinic 0, attacker = clinic N-1.
          honest view:  the sum of the N - 1 other clinics (what any participant learns by design)
          cancel view:  the victim's sum alone
        Membership of the victim's images against held-out non-members: the calibrated leverage attack of
        gram_tracing (best over lam in LAMS_CAL) and, when the view has fewer images than dimensions, the range
        test (a member lies in the span of the Gram; exact). Predictor PG (gram_tracing.pg_predict, public images
        only) for both views.
Run:    FCL_PROFILE=v2 python experiments/cancel_attack.py --part crypto --out results/deep_prompts/cancel_crypto.json
        FCL_PROFILE=v2 python experiments/cancel_attack.py --part leak --out results/deep_prompts/cancel_leak.json
        python experiments/cancel_attack.py --stats results/deep_prompts/cancel_crypto.json \\
            results/deep_prompts/cancel_leak.json --out results/deep_prompts/cancel_stats.json
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import gram_tracing as GT  # noqa: E402
import leakage_law as LL  # noqa: E402

CONFIRM = GT.CONFIRM                      # organamnist, organcmnist, organsmnist, dermamnist
SEEDS_CRYPTO = [351, 352]
SEEDS_LEAK = [341, 342, 343, 344, 345]
NS_CRYPTO = [3, 5, 10]
N_CRYPTO_IMG = 150
CLINICS = [3, 5, 10, 20]
PER_CLINIC = [150, 300, 1000]
N_PUBLIC = GT.N_PUBLIC                    # 3000
N_EVAL = GT.N_EVAL                        # 500
REFUSE = "does not decrypt to statistics"


# ---------------------------------------------------------------- crypto part
def _tool(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "apps", "clinic_tool.py"), *map(str, args)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, FCL_PROFILE="v2", PYTHONIOENCODING="utf-8"))
    return r.returncode, (r.stdout + r.stderr).strip()


def _ok(*args):
    rc, out = _tool(*args)
    if rc:
        raise RuntimeError(f"{args[0]}: {out[-300:]}")
    return out


def crypto_run(flag, seed, N, masks, attack=True):
    from core import he_files as hf
    from core import mhe
    from core.analytic import client_stats, feature_map
    F, y = GT.features(flag)
    K = int(y.max()) + 1
    classes = [f"c{k}" for k in range(K)]
    idx = np.random.default_rng([seed, N]).permutation(len(y))[:N * N_CRYPTO_IMG].reshape(N, N_CRYPTO_IMG)
    W = tempfile.mkdtemp(prefix="cancel_")
    D = os.path.join(W, "cons")
    st = [os.path.join(W, f"s{i}") for i in range(N)]
    ups = [os.path.join(W, f"u{i}.npz") for i in range(N)]
    try:
        _ok("init", "--dir", D, "--classes", *classes, "--scheme", "threshold", "--parties", N,
            *([] if masks else ["--no-pairmask"]))
        for i in range(N):
            _ok("keyshare", "--dir", D, "--state", st[i], "--party", i)
        for i in range(N):
            _ok("pin", "--dir", D, "--state", st[i], "--trust-dir")
        _ok("combinekeys", "--dir", D)
        t_enc = []
        for i in range(N):
            f = os.path.join(W, f"f{i}.npz")
            np.savez(f, X=F[idx[i]], y=y[idx[i]], classes=np.asarray(classes))
            t0 = time.perf_counter()
            _ok("encrypt", "--dir", D, "--state", st[i], "--features", f, "--out", ups[i])
            t_enc.append(time.perf_counter() - t0)
        # time of the masking step alone (the same call clinic_tool makes), on a fresh encryption of clinic 0
        t_mask = None
        if masks:
            mhe.write_vec(os.path.join(W, "z.f64"), np.zeros(hf.load_update(ups[0])[1]["n_floats"]))
            mhe.run("encrypt", "-dir", D, "-in", os.path.join(W, "z.f64"), "-out", os.path.join(W, "z.ct"))
            t0 = time.perf_counter()
            mhe.run_helper("pairmask", "-dir", D, "-state", st[0], "-round", 99, "-in", os.path.join(W, "z.ct"),
                           "-out", os.path.join(W, "zm.ct"))
            t_mask = time.perf_counter() - t0
        size = os.path.getsize(ups[0])
        from core.analytic import pack
        if not attack:                    # an honest round: precision of the decrypted sum
            sh = []
            for i in range(N):
                p = os.path.join(W, f"sh{i}.npz")
                _ok("decshare", "--dir", D, "--state", st[i], "--updates", *ups, "--out", p)
                sh.append(p)
            _ok("apply", "--dir", D, "--state", st[0], "--updates", *ups, "--shares", *sh)
            m = np.load(os.path.join(st[0], "model.npz"))
            G, C = client_stats(feature_map(F[idx.ravel()]), y[idx.ravel()], K)
            rel_h = float(np.linalg.norm(np.r_[(m["G"] - G).ravel(), (m["C"] - C).ravel()])
                          / np.linalg.norm(np.r_[G.ravel(), C.ravel()]))
            return {"dataset": flag, "seed": seed, "N": N, "masks": masks, "attack": False,
                    "n_per_clinic": N_CRYPTO_IMG, "honest_round_rel_err": rel_h, "update_bytes": size,
                    "encrypt_s_mean": float(np.mean(t_enc)), "pairmask_s": t_mask}
        # the deviating clinic N-1 cancels clinics 1..N-2
        bl, meta = hf.load_update(ups[N - 1])
        own = os.path.join(W, "own.ct")
        open(own, "wb").write(bl[0])
        cancel = []
        for j in range(1, N - 1):
            p = os.path.join(W, f"c{j}.ct")
            open(p, "wb").write(hf.load_update(ups[j])[0][0])
            cancel.append(p)
        forged = os.path.join(W, "forged.ct")
        mhe.run_helper("cancel", "-dir", D, "-own", own, "-out", forged, *cancel)
        mhe.run("sign", "-state", st[N - 1], "-in", forged,
                "-context", f"update|party={meta['party']}|round={meta['round']}", "-out", forged + ".sig")
        hf.save_update(ups[N - 1], [open(forged, "rb").read(), open(forged + ".sig", "rb").read()], meta)
        with open(os.path.join(st[N - 1], "last_update.txt"), "w") as fh:
            fh.write(f"{meta['round']} {hashlib.sha256(open(forged, 'rb').read()).hexdigest()}")
        shares, refused_share = [], 0
        for i in range(N):
            sh = os.path.join(W, f"sh{i}.npz")
            rc, _ = _tool("decshare", "--dir", D, "--state", st[i], "--updates", *ups, "--out", sh)
            refused_share += rc != 0
            shares.append(sh)
        # the attacker's view: decrypt the forged sum directly (what its own apply would add)
        with tempfile.TemporaryDirectory() as tmp:
            parts = []
            for i, f in enumerate(ups):
                p = os.path.join(tmp, f"u{i}.ct")
                open(p, "wb").write(hf.load_update(f)[0][0])
                parts.append(p)
            mhe.run("add", "-dir", D, "-out", os.path.join(tmp, "s.ct"), *parts)
            sh_files = []
            for i in range(N):
                p = os.path.join(tmp, f"d{i}.sh")
                mhe.run("decshare", "-dir", D, "-state", st[i], "-in", os.path.join(tmp, "s.ct"), "-out", p)
                sh_files.append(p)
            mhe.run("combinedec", "-dir", D, "-in", os.path.join(tmp, "s.ct"), "-out", os.path.join(tmp, "v.f64"),
                    *sh_files)
            v = mhe.read_vec(os.path.join(tmp, "v.f64"))[:meta["n_floats"]]
        vict = pack(*client_stats(feature_map(F[idx[0]]), y[idx[0]], K))
        ownv = pack(*client_stats(feature_map(F[idx[N - 1]]), y[idx[N - 1]], K))
        rel = float(np.linalg.norm(v - ownv - vict) / np.linalg.norm(vict))
        refused_apply = 0
        for i in range(N):
            rc, out = _tool("apply", "--dir", D, "--state", st[i], "--updates", *ups, "--shares", *shares)
            refused_apply += rc != 0 and REFUSE in out
        return {"dataset": flag, "seed": seed, "N": N, "masks": masks, "attack": True,
                "n_per_clinic": N_CRYPTO_IMG,
                "rel_err_victim_estimate": rel, "max_abs_decrypted": float(np.abs(v).max()),
                "shares_refused": int(refused_share), "apply_refused": int(refused_apply), "update_bytes": size,
                "encrypt_s_mean": float(np.mean(t_enc)), "pairmask_s": t_mask}
    finally:
        shutil.rmtree(W, ignore_errors=True)


# ---------------------------------------------------------------- leak part
def _range_scores(G, X):
    """Higher = member: minus the norm of x outside the span of G (exact membership when rank < dimension)."""
    w, V = np.linalg.eigh(G)
    Vr = V[:, w > w.max() * 1e-8]
    return -np.linalg.norm(X - (X @ Vr) @ Vr.T, axis=1)


def _view_auc(public, G, n_view, X, lab):
    d = G.shape[0]
    ev, U = GT.spectrum(public)
    cal = max(LL.auc(GT.calibrated_scores(G, X, GT.calib_matrix(ev, U, n_view, lam), lam), lab)
              for lam in GT.LAMS_CAL)
    rng_t = LL.auc(_range_scores(G, X), lab) if n_view < d else None
    return cal, rng_t


def leak_run(flag, seed):
    F0, _ = GT.features(flag)
    F = F0[np.random.default_rng(seed).permutation(len(F0))]
    public, pool = F[:N_PUBLIC], F[N_PUBLIC:]
    non = pool[-N_EVAL:]
    pool = pool[:-N_EVAL]
    etas = {lam: GT.eta_estimate(public, lam) for lam in GT.LAMS_CAL}
    out = {"dataset": flag, "seed": seed, "cells": []}
    for N in CLINICS:
        for n in PER_CLINIC:
            if N * n > len(pool):
                continue
            rng = np.random.default_rng([seed, N, n])
            idx = rng.permutation(len(pool))[:N * n].reshape(N, n)
            Gs = [pool[i].T @ pool[i] for i in idx]
            vic = pool[idx[0]]
            mem = vic[rng.choice(n, min(n, N_EVAL), replace=False)]
            X = np.vstack([mem, non])
            lab = np.r_[np.ones(len(mem)), np.zeros(len(non))].astype(int)
            honest = sum(Gs[:N - 1])
            n_h = (N - 1) * n
            cal_h, rng_h = _view_auc(public, honest, n_h, X, lab)
            cal_c, rng_c = _view_auc(public, Gs[0], n, X, lab)
            best = lambda c, r: max(c, r) if r is not None else c  # noqa: E731
            pg = lambda m: (max(GT.pg_predict(public, m, lam, etas[lam]) for lam in GT.LAMS_CAL)  # noqa: E731
                            if m > public.shape[1] + 1 else 1.0)
            out["cells"].append({"N": N, "n": n, "n_honest_view": n_h,
                                 "honest_cal": cal_h, "honest_range": rng_h, "honest_best": best(cal_h, rng_h),
                                 "cancel_cal": cal_c, "cancel_range": rng_c, "cancel_best": best(cal_c, rng_c),
                                 "pg_honest": pg(n_h), "pg_cancel": pg(n)})
    return out


# ---------------------------------------------------------------- statistics
def stats(paths):
    runs = []
    for p in paths:
        runs += json.load(open(p))["runs"]
    cr = [r for r in runs if "masks" in r]
    lk = [c | {"dataset": r["dataset"], "seed": r["seed"]} for r in runs if "cells" in r for c in r["cells"]]
    out = {}
    if cr:
        nm = [r for r in cr if r["attack"] and not r["masks"]]
        wm = [r for r in cr if r["attack"] and r["masks"]]
        hm = [r for r in cr if not r["attack"] and r["masks"]]
        hp = [r for r in cr if not r["attack"] and not r["masks"]]
        sizes = {(r["N"], r["masks"]) for r in cr}
        same_size = all(len({r["update_bytes"] for r in cr if r["N"] == N}) == 1 for N, _ in sizes)
        out["crypto"] = {
            "C1_no_masks_max_rel_err": max(r["rel_err_victim_estimate"] for r in nm) if nm else None,
            "C1_supported": bool(nm) and all(r["rel_err_victim_estimate"] <= 1e-6 and r["shares_refused"] == 0
                                             and r["apply_refused"] == 0 for r in nm),
            "C2_masks_min_max_abs": min(r["max_abs_decrypted"] for r in wm) if wm else None,
            "C2_masks_apply_refused": [f"{r['apply_refused']}/{r['N']}" for r in wm],
            "C2_honest_masked_max_rel_err": max(r["honest_round_rel_err"] for r in hm) if hm else None,
            "C2_honest_plain_max_rel_err": max(r["honest_round_rel_err"] for r in hp) if hp else None,
            "C2_supported": bool(wm) and bool(hm) and all(r["apply_refused"] == r["N"]
                                                          and r["max_abs_decrypted"] >= 1e12 for r in wm)
                            and all(r["honest_round_rel_err"] <= 1e-6 for r in hm),
            "C3_pairmask_s_max": max(r["pairmask_s"] for r in cr if r["pairmask_s"] is not None) if wm else None,
            "C3_update_bytes_unchanged": same_size,
            "runs": len(cr)}
        out["crypto"]["C3_supported"] = (out["crypto"]["C3_pairmask_s_max"] is not None
                                         and out["crypto"]["C3_pairmask_s_max"] <= 1.0 and same_size)
    if lk:
        def mean_cell(N, n, key):
            v = [c[key] for c in lk if c["N"] == N and c["n"] == n and c[key] is not None]
            return float(np.mean(v)) if v else None
        cells = sorted({(c["N"], c["n"]) for c in lk})
        table = [{"N": N, "n": n, **{k: mean_cell(N, n, k) for k in
                                     ("honest_best", "cancel_best", "pg_honest", "pg_cancel")}} for N, n in cells]
        d = 384
        l1b = [c["cancel_best"] for c in lk if c["n"] < d]
        l1 = [c["cancel_best"] - c["honest_best"] for c in lk if c["n"] < d and c["N"] == 20]
        l2 = [c["cancel_best"] - c["honest_best"] for c in lk if c["n"] >= 1000 and c["N"] >= 5]
        pg_c = [abs(c["pg_cancel"] - c["cancel_cal"]) for c in lk if c["n"] > d]
        pg_h = [abs(c["pg_honest"] - c["honest_cal"]) for c in lk if c["n_honest_view"] > d]
        out["leak"] = {
            "table": table,
            "L1_cancel_auc_min_n_below_d": float(np.min(l1b)),
            "L1_gain_mean_N20_n_below_d": float(np.mean(l1)) if l1 else None,
            "L1_supported": bool(float(np.min(l1b)) >= 0.999 and bool(l1) and float(np.mean(l1)) >= 0.10),
            "L2_gain_mean_n1000_N5plus": float(np.mean(l2)) if l2 else None,
            "L2_supported": bool(bool(l2) and float(np.mean(l2)) >= 0.05),
            "L3_pg_mae_cancel_n_above_d": float(np.mean(pg_c)) if pg_c else None,
            "L3_pg_mae_honest_view": float(np.mean(pg_h)) if pg_h else None,
            "L3_supported": bool(pg_c) and bool(pg_h) and bool(max(np.mean(pg_c), np.mean(pg_h)) <= 0.03),
            "cells": len(lk)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["crypto", "leak"])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--clinics", nargs="+", type=int, default=None, help="crypto part: values of N")
    ap.add_argument("--stats", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
    elif a.part == "crypto":
        runs = []
        for flag in a.datasets or CONFIRM[:1]:
            for seed in a.seeds or SEEDS_CRYPTO:
                for N in a.clinics or NS_CRYPTO:
                    for masks in (False, True):
                        for attack in (True, False):
                            t0 = time.time()
                            r = crypto_run(flag, seed, N, masks, attack)
                            runs.append(r)
                            what = (f"attacker's rel. error {r['rel_err_victim_estimate']:.2e}, apply refused "
                                    f"{r['apply_refused']}/{N}" if attack else
                                    f"honest round rel. error {r['honest_round_rel_err']:.2e}")
                            print(f"{flag} seed {seed} N {N} masks {masks} attack {attack}: {what}, "
                                  f"{time.time() - t0:.0f} s", flush=True)
        res = {"runs": runs}
    else:
        runs = []
        for flag in a.datasets or CONFIRM:
            for seed in a.seeds or SEEDS_LEAK:
                t0 = time.time()
                runs.append(leak_run(flag, seed))
                for c in runs[-1]["cells"]:
                    print(f"{flag} seed {seed} N {c['N']:2d} n {c['n']:4d}: honest {c['honest_best']:.3f} "
                          f"(PG {c['pg_honest']:.3f})  cancel {c['cancel_best']:.3f} (PG {c['pg_cancel']:.3f})",
                          flush=True)
                print(f"  {time.time() - t0:.0f} s", flush=True)
        res = {"runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
