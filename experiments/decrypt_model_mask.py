#!/usr/bin/env python3
"""What to decrypt, post hoc (review 12): attacks on the decrypted masked matrix and a two-sided mask against them.

In the masked solve (experiments/decrypt_model_privacy.py, R1) the clinics decrypt M_t = R_t A_t after every task t,
A_t = a_t G_t + c_t I. With Gaussian R, M^T M / d estimates A^2 from d samples, and a member x of the last task raises
|A_3 x| in directions where the other images vary little. The pre-specified mask attacks (mask_w05, mask_plain) used
a covariance estimated as sqrtm(M^T M / d) for tracing; a reviewer showed that a direct norm test is stronger.

Attacks on the decrypted M_t (P_k projects out the top k eigenvectors of the attacker's reference second moment H,
from public images plus its own; B_t = a_t n_t H + c_t I is the attacker's model of A_t without the candidate):
    mpub_k    |M_3 P_k x|^2 / (d x^T P_k B_3^2 P_k x)
    mratio_k  |M_3 P_k x|^2 / |M_2 P_k x|^2                       (no public images needed)
    mdiff_k   mpub of task 3 minus mpub of task 2
    mspec     sum_i (u_i^T x)^2 (lam3_i - beta3_i) / beta3_i: the eigenvalues lam3 of A_3 read from M_3^T M_3 / d
              (gauss) or M_3^T M_3 (twosided, where they are exact) matched in order to the eigenpairs (beta3_i, u_i)
              of B_3; the only use of the spectrum, which the two-sided mask still reveals
for k in K_GRID, and *_sel: the k that the attacker picks itself, by the AUC of its own last-task images (members
of A_3, not of A_2) against held-out public images. The pre-specified mask attacks are recomputed for every mask.

Masks:
    gauss     R_t of the confirmed runs (seeded exactly as in decrypt_model_privacy.run)
    twosided  M_t = R_t A_t S_t with R_t and S_t secret Haar-orthogonal matrices (core.masks.haar_orthogonal; new
              seeds), so that M_t^T M_t = S_t^T A_t^2 S_t reveals the spectrum of A_t but not its eigenvectors, and
              cond(M_t) = cond(A_t) (no amplification of the CKKS error); the clinics decrypt M_t and
              V_t = R_t mu_t, solve Z_t = M_t^-1 V_t = S_t^-1 A_t^-1 mu_t and receive W1_t = S_t Z_t (Z_t
              re-encrypted, S_t applied by the server, one more joint decryption of d x K values).
              The attacks above are run on M_t as the attacker
              sees it, plus 'zspan': the norm test restricted to span(W1_t), the only directions in which the attacker
              can undo S_t (it knows Z_t = S_t^-1 W1_t and W1_t).
The released classifiers are identical for both masks (checked), so every attack on the classifiers is unchanged.

    FCL_PROFILE=v2 python experiments/decrypt_model_mask.py --out results/deep_prompts/decrypt_model_mask.json
    python experiments/decrypt_model_mask.py --stats results/deep_prompts/decrypt_model_mask*.json \
        --stats-out results/deep_prompts/decrypt_model_mask_stats.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decrypt_model_privacy as D  # noqa: E402
import means_privacy as MP  # noqa: E402

from core.analytic import lda_weights  # noqa: E402
from core.masks import haar_orthogonal  # noqa: E402

K_GRID = (0, 8, 32, 128)
FAMILIES = ("mpub", "mratio", "mdiff")
MASKS = ("gauss", "twosided")


def rebuild(F, y, K, regime, seed):
    """The federation of D.run (same rng calls): candidates, cumulative sums per task, released quantities."""
    nc, ni, nonid, newcls = D.REGIMES[regime]
    rng = np.random.default_rng(seed)
    clinics = D.make_fed(y, nc, ni, nonid, rng, K)
    if newcls:
        groups = np.array_split(np.random.default_rng(1000 + seed).permutation(K), D.TASKS)
        T = [[c[np.isin(y[c], g)] for g in groups] for c in clinics]
    else:
        T = [np.array_split(c, D.TASKS) for c in clinics]
    pool = np.setdiff1d(np.arange(len(y)), np.concatenate(clinics))
    a_ = nc - 1
    mem_all = np.concatenate([T[j][-1] for j in range(a_)])
    mem, non = MP.matched_candidates(mem_all, y[mem_all], pool, y[pool], np.random.default_rng(7000 + seed))
    Fc, yc = np.concatenate([F[mem], F[non]]), np.concatenate([y[mem], y[non]])
    lab = np.r_[np.ones(len(mem)), np.zeros(len(non))].astype(int)
    st = [[D.sums(F[T[i][t]], y[T[i][t]], K) for t in range(D.TASKS)] for i in range(nc)]

    def cum(who, upto):
        return tuple(sum(st[i][t][j] for i in who for t in range(upto)) for j in range(3))

    return dict(T=T, pool=pool, a_=a_, non=non, Fc=Fc, yc=yc, lab=lab, cum=cum, nc=nc)


def release(F, fed, seed, mask):
    """Per task: (W, b, tau, a, c, M_seen, extra) for the given mask; checks the exact LDA."""
    d = F.shape[1]
    out = []
    for t in range(1, D.TASKS + 1):
        G, C, N = fed["cum"](range(fed["nc"]), t)
        R = np.random.default_rng(10_000 * seed + t).normal(size=(d, d))       # the confirmed runs' mask
        W, b, (tau, a, c, Mm) = D.masked_lda(G, C, N, R)
        extra = None
        if mask == "twosided":
            R = haar_orthogonal(d, np.random.default_rng(95_000 * seed + t))
            S = haar_orthogonal(d, np.random.default_rng(90_000 * seed + t))
            A = a * G + c * np.eye(d)
            ok = N > 0.5
            mu = C / np.where(ok, N, 1.0)[None, :]
            mu[:, ~ok] = 0.0
            Mm = R @ A @ S
            Z = np.linalg.solve(Mm, R @ mu)
            W1 = S @ Z
            W1_ref = np.linalg.solve(A, mu)
            assert np.abs(W1 - W1_ref).max() <= 1e-6 * np.abs(W1_ref).max(), "two-sided solve not exact"
            extra = (Z, W1)
        out.append((W, b, tau, a, c, Mm, extra))
    W_ref, _ = lda_weights(*fed["cum"](range(fed["nc"]), D.TASKS), shrink=D.SHRINK)
    assert np.abs(out[-1][0] - W_ref).max() <= 1e-6 * np.abs(W_ref).max()
    return out


def norm_scores(Fc, Ms, rels, H, ntot, d, two_sided=False):
    """mpub/mratio/mdiff for every k and mspec, on candidates Fc."""
    ev, U = np.linalg.eigh(H)
    U, ev = U[:, ::-1], ev[::-1]
    sc = {}
    a3, c3 = rels[-1]
    beta = a3 * ntot[-1] * ev + c3
    lam = np.sqrt(np.clip(np.linalg.eigvalsh(Ms[-1].T @ Ms[-1] / (1.0 if two_sided else d)), 0, None))[::-1]
    sc["mspec"] = ((Fc @ U) ** 2) @ ((lam - beta) / beta)
    for k in K_GRID:
        P = np.eye(d) - U[:, :k] @ U[:, :k].T
        X = Fc @ P                                   # rows P x
        num = [np.sum((X @ Ms[t].T) ** 2, 1) for t in range(len(Ms))]
        den = []
        for t, (a, c) in enumerate(rels):
            Bt = a * ntot[t] * H + c * np.eye(d)
            den.append(d * np.sum((X @ Bt) ** 2, 1) + 1e-30)
        sc[f"mpub_{k}"] = num[-1] / den[-1]
        sc[f"mratio_{k}"] = num[-1] / (num[-2] + 1e-30)
        sc[f"mdiff_{k}"] = num[-1] / den[-1] - num[-2] / den[-2]
    return sc


def premask_scores(F, y, K, fed, rel, models, Ns, div):
    """The pre-specified mask attacks of D.run (tracing with a covariance from sqrtm(M^T M / d)) for any mask."""
    from scipy.linalg import sqrtm
    cum, a_ = fed["cum"], fed["a_"]
    own_all = cum([a_], D.TASKS)
    Sw = MP.within_cov(*own_all, 0.5)
    est = []
    for t in range(D.TASKS):
        a, Mm = rel[t]
        A_hat = np.real(sqrtm(Mm.T @ Mm / div))
        mu_h = MP.within_cov(*cum([a_], t + 1), D.SHRINK) @ models[t]
        est.append(A_hat - a * (mu_h * Ns[t][None]) @ mu_h.T)
    Cp = [est[t] @ models[t] * Ns[t][None] for t in range(D.TASKS)]
    Co = [Cp[t] - cum([a_], t + 1)[1] for t in range(D.TASKS)]
    No = [Ns[t] - cum([a_], t + 1)[2] for t in range(D.TASKS)]
    CLh, NLh = Co[-1] - Co[-2], No[-1] - No[-2]
    mLh, mRh = CLh / np.maximum(NLh, 1)[None], Co[-2] / np.maximum(No[-2], 1)[None]
    Fc, yc = fed["Fc"], fed["yc"]
    return {"mask_w05": MP.tracing_scores(Fc, yc, mLh, np.maximum(NLh, 1), mRh, np.maximum(No[-2], 1), Sw),
            "mask_plain": MP.tracing_scores(Fc, yc, mLh, np.maximum(NLh, 1), mRh, np.maximum(No[-2], 1), None)}


def run(F, y, K, regime, seed, n_perm=200):
    from prompt_privacy import tpr_at
    fed = rebuild(F, y, K, regime, seed)
    d = F.shape[1]
    Fc, lab, a_ = fed["Fc"], fed["lab"], fed["a_"]
    own = np.concatenate(fed["T"][a_])
    own_last = fed["T"][a_][-1]
    public = np.setdiff1d(fed["pool"], fed["non"])
    pr = np.random.default_rng(80_000 + seed).permutation(public)
    calib_non = pr[: min(len(own_last), len(pr) // 3)]        # held-out public images: the attacker's non-members
    ref = np.concatenate([pr[len(calib_non):], own])
    H = F[ref].T @ F[ref] / len(ref)
    out = {}
    for mask in MASKS:
        rel = release(F, fed, seed, mask)
        ntot = [float(fed["cum"](range(fed["nc"]), t + 1)[2].sum()) for t in range(D.TASKS)]
        Ms = [r[5] for r in rel]
        ac = [(r[3], r[4]) for r in rel]
        ts = mask == "twosided"
        sc = norm_scores(Fc, Ms, ac, H, ntot, d, ts)
        cal = norm_scores(np.concatenate([F[own_last], F[calib_non]]), Ms, ac, H, ntot, d, ts)
        cal_lab = np.r_[np.ones(len(own_last)), np.zeros(len(calib_non))].astype(int)
        for fam in FAMILIES:
            best = max(K_GRID, key=lambda k, fam=fam: D.auc(cal[f"{fam}_{k}"], cal_lab))
            sc[f"{fam}_sel"] = sc[f"{fam}_{best}"]
            out[f"{mask}|{fam}_sel_k"] = int(best)
        Ns = [fed["cum"](range(fed["nc"]), t + 1)[2] for t in range(D.TASKS)]
        sc.update(premask_scores(F, y, K, fed, [(r[3], r[5]) for r in rel], [r[0] for r in rel], Ns,
                                 1.0 if ts else d))
        if mask == "twosided":
            # the attacker can undo S only on span(W1): project candidates on it and use Z to map them
            Z, W1 = rel[-1][6]
            Zp, W1p = rel[-2][6]
            al = np.linalg.lstsq(W1, Fc.T, rcond=None)[0]               # x ~ W1 alpha
            alp = np.linalg.lstsq(W1p, Fc.T, rcond=None)[0]
            n3 = np.sum((Ms[-1] @ (Z @ al)) ** 2, 0)
            n2 = np.sum((Ms[-2] @ (Zp @ alp)) ** 2, 0)
            sc["zspan_ratio"] = n3 / (n2 + 1e-30)
        aucs = {k: D.auc(v, lab) for k, v in sc.items()}
        for k, v in aucs.items():
            out[f"{mask}|{k}"] = v
        grid = [k for k in aucs if not k.endswith("_sel")]
        out[f"{mask}|worst_grid"] = max(aucs[k] for k in grid)
        out[f"{mask}|top_grid"] = max(grid, key=lambda k: aucs[k])
        sel = [k for k in aucs if k.endswith("_sel")] + ["mask_w05", "mask_plain", "mspec"] + \
            (["zspan_ratio"] if mask == "twosided" else [])
        out[f"{mask}|worst_sel"] = max(aucs[k] for k in sel)
        out[f"{mask}|tpr1_worst_grid"] = float(max(tpr_at(sc[k], lab) for k in grid))
        prng = np.random.default_rng(50_000 + seed)
        null = [max(D.auc(sc[k], p_) for k in grid) for p_ in (prng.permutation(lab) for _ in range(n_perm))]
        out[f"{mask}|worst_grid_p"] = float((1 + np.sum(np.array(null) >= out[f"{mask}|worst_grid"] - 1e-12))
                                            / (n_perm + 1))
        if mask == "gauss":
            out["gauss_premask_check"] = (aucs["mask_w05"], aucs["mask_plain"])
    out["members"] = int(lab.sum())
    return out


PRIMARY = ("n1000", "n150_noniid", "n150_c10", "cls_n1000", "cls_n150_noniid")


def stats(paths):
    """Summary fixed in the review-12 protocol: per mask and regime the mean strongest AUC over the attack grid and
    over the attacker-selected attacks, TPR at 1 %, the number of runs with permutation p < 0.05 (null of the
    maximum over the grid), and the decision TS1: share of the primary runs with p < 0.05 at most 0.10 for the
    two-sided mask."""
    runs = []
    for p_ in paths:
        runs += json.load(open(p_, encoding="utf-8"))["runs"]
    out = {"runs": len(runs), "per_regime": {}}
    for rg in sorted({r["regime"] for r in runs}):
        v = [r for r in runs if r["regime"] == rg]
        e = {"runs": len(v), "datasets": len({r["dataset"] for r in v})}
        for m in MASKS:
            g = np.array([r[f"{m}|worst_grid"] for r in v])
            e[m] = {"worst_grid_mean": float(g.mean()), "worst_grid_max": float(g.max()),
                    "worst_sel_mean": float(np.mean([r[f"{m}|worst_sel"] for r in v])),
                    "tpr1_worst_grid_mean": float(np.mean([r[f"{m}|tpr1_worst_grid"] for r in v])),
                    "p_below_005": int(sum(r[f"{m}|worst_grid_p"] < 0.05 for r in v)),
                    "top_attacks": {k: int(sum(r[f"{m}|top_grid"] == k for r in v))
                                    for k in sorted({r[f"{m}|top_grid"] for r in v})}}
        e["twosided_below_gauss"] = int(sum(r["twosided|worst_grid"] < r["gauss|worst_grid"] for r in v))
        if all("worst_R1_strong_lira" in r for r in v):
            e["gauss_grid_above_lira_strong"] = int(sum(r["gauss|worst_grid"] > r["worst_R1_strong_lira"]
                                                        for r in v))
        out["per_regime"][rg] = e
    prim = [r for r in runs if r["regime"] in PRIMARY]
    out["primary_runs"] = len(prim)
    for m in MASKS:
        sig = sum(r[f"{m}|worst_grid_p"] < 0.05 for r in prim)
        out[f"{m}_primary_p_below_005"] = int(sig)
        out[f"{m}_primary_share_p_below_005"] = sig / max(1, len(prim))
        out[f"{m}_primary_worst_grid_mean"] = float(np.mean([r[f"{m}|worst_grid"] for r in prim]))
    out["TS1_supported"] = bool(out["twosided_primary_share_p_below_005"] <= 0.10)
    # the strongest attack on what a participant decrypts in the masked solve: released classifiers (offline
    # LiRA and the pre-specified attacks) or the masked matrices, whichever is stronger, per run
    if all("worst_R1_strong_lira" in r for r in prim):
        for m in MASKS:
            w = [max(r["worst_R1_strong_lira"], r[f"{m}|worst_grid"]) for r in prim]
            out[f"{m}_worst_all_mean"] = float(np.mean(w))
            out[f"{m}_mask_attack_strongest_runs"] = int(sum(r[f"{m}|worst_grid"] > r["worst_R1_strong_lira"]
                                                              for r in prim))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", nargs="+", help="summarise these result files (written by earlier runs) and exit")
    ap.add_argument("--stats-out")
    ap.add_argument("--datasets", nargs="+", default=list(D.DATASETS))
    ap.add_argument("--regimes", nargs="+", default=list(D.REGIMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(201, 211)))
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        if a.stats_out:
            with open(a.stats_out, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
        print(json.dumps(res, indent=1))
        return
    if not a.out:
        ap.error("--out is required")
    ref = {(r["dataset"], r["regime"], r["seed"]): r
           for r in json.load(open(os.path.join(ROOT, "results", "deep_prompts", "decrypt_model.json")))["runs"]}
    lira = {}
    lp = os.path.join(ROOT, "results", "deep_prompts", "decrypt_model_lira.json")
    if os.path.exists(lp):
        lira = {(r["dataset"], r["regime"], r["seed"]): r for r in json.load(open(lp))["runs"]}
    runs, skipped = [], []
    if os.path.exists(a.out):
        prev = json.load(open(a.out, encoding="utf-8"))
        runs, skipped = prev["runs"], prev["skipped"]
    done = {(r["dataset"], r["regime"], r["seed"]) for r in runs + skipped}
    for flag in a.datasets:
        F, y = D.features(flag)
        K = int(y.max()) + 1
        for rg in a.regimes:
            for seed in a.seeds:
                if (flag, rg, seed) in done:
                    continue
                try:
                    r = run(F, y, K, rg, seed, a.n_perm)
                except ValueError as e:
                    skipped.append({"dataset": flag, "regime": rg, "seed": seed, "why": str(e)})
                    continue
                o = ref.get((flag, rg, seed))
                if o is not None:          # the recomputed pre-specified mask attacks equal the confirmed ones
                    dev = max(abs(o["mask_w05"] - r["gauss_premask_check"][0]),
                              abs(o["mask_plain"] - r["gauss_premask_check"][1]))
                    assert dev < 1e-3, (flag, rg, seed, dev)
                    r["dev_from_confirmed"] = dev
                lr = lira.get((flag, rg, seed))
                if lr is not None:
                    r["worst_R1_strong_lira"] = lr["worst_R1_strong"]
                    r["worst_R0_strong_lira"] = lr["worst_R0_strong"]
                r.update(dataset=flag, regime=rg, seed=seed)
                runs.append(r)
                print(f"{flag} {rg} {seed}: gauss grid {r['gauss|worst_grid']:.3f} ({r['gauss|top_grid']}) sel "
                      f"{r['gauss|worst_sel']:.3f}; twosided grid {r['twosided|worst_grid']:.3f} sel "
                      f"{r['twosided|worst_sel']:.3f}; LiRA-strong {r.get('worst_R1_strong_lira', float('nan')):.3f}",
                      flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump({"runs": runs, "skipped": skipped, "k_grid": list(K_GRID)}, fh, indent=1)


if __name__ == "__main__":
    main()
