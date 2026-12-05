"""Second-moment tracing: how much a released Gram sum G = sum_i f_i f_i^T tells about membership.

Three parts.

law    A participant (or, without encryption, the server) holds G of n images and m_ref public images of the
       modality. The leverage attack of leakage_law.py scores x by -x^T (G + lam I)^-1 x. Here the score is
       calibrated per candidate, as offline LiRA calibrates a loss:
           s(x) = -x^T (G + lam I)^-1 x / x^T B x,   B = deterministic equivalent of E[(G + lam I)^-1]
       built from the public images only. A member lowers its own form by the factor 1/(1 + h), h ~ x^T B x
       (Sherman-Morrison); the calibration removes most of the spread of the form across candidates.
       Predictor PG, from public images only:
           AUC = mean_x Phi( log(1 + h(x)) / sqrt(2 s2) ),   s2 = eta (2/(n - d) + 2/(m_ref - d)),
       h(x) for 1000 public plug-in points, eta = the excess variance of the calibrated form over the Gaussian
       value, measured on a three-way split of the public images. The second term is the error of the
       attacker's own calibration: the attack gets stronger with more public images (m_ref -> inf: n_safe ~ d^2).
       Also measured at the cohort size n* of the earlier design rule (leakage_law.rule_n).
large  The same on the half of the full PathMNIST training features (89 996) that development never touched:
       n up to 28 000, m_ref in {3000, 9000}.
audit  What analytic-FL methods upload in the clear to the server, one client, n images:
           full Gram (AFL, AFCL, Fed3R, FedHiP, STSA), raw 384-d or random ReLU features M in {1250, 2048}
           (the expansions used with ViT backbones by STSA and FedRAN);
           FedRAN's rank-r summary (top-r right singular vectors of the client's feature matrix), r = 512;
           class sums of KD = 10 dummy clients (STSA-E) and class sums of the whole client.
       Attacks: range test (n < dimension: a member lies in the span of G; reference-free, exact), calibrated
       leverage (full Gram), residual outside the summary span (FedRAN), tracing of the client's class means
       against the public mean, whitened by the public covariance (max over dummy subsets for STSA-E).
Run:   FCL_PROFILE=v2 python experiments/gram_tracing.py --part law --out results/deep_prompts/gram_tracing_law.json
       (likewise --part large, --part audit; then --stats with the three files)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import leakage_law as LL  # noqa: E402

CONFIRM = ["organamnist", "organcmnist", "organsmnist", "dermamnist"]
SEEDS_LAW = [311, 312, 313, 314, 315]
SEEDS_LARGE = [321, 322, 323]
SEEDS_AUDIT = [331, 332, 333]
N_PUBLIC = 3000
N_PLUG = 1000
N_EVAL = 500
NS_LAW = [600, 1200, 2400, 4800, 8000]
LAMS_CAL = [1e-4, 1e-2]            # the attacker's choice; the predictor is judged on these
LAMS_DESC = [1.0]                  # descriptive only (PG over-predicts there on development data)
NS_LARGE = [10000, 20000, 28000]
MREFS_LARGE = [3000, 9000]
N_EVAL_LARGE = 1000
NS_AUDIT = [100, 300, 1000, 3000]
MS_AUDIT = [None, 1250, 2048]
FEDRAN_R = 512
KD = 10
TARGET = 0.55
PATH_FULL = os.path.join(ROOT, "data", "features_primary_full_v2.npz")
PATH_DEV = os.path.join(ROOT, "data", "decrypt_model", "pathmnist_train_v2.npz")


# ---------------------------------------------------------------- attack and predictor
def spectrum(P):
    S = P.T @ P / len(P)
    ev, U = np.linalg.eigh(S)
    return np.clip(ev, 1e-12, None), U


def calib_matrix(ev, U, n, lam):
    """B = deterministic equivalent of E[(G + lam I)^-1] for G a Gram of n images with second moment U ev U^T."""
    return LL.det_equiv(ev, U, n, lam / n) / n


def calibrated_scores(G, X, B, lam):
    """Higher = member: -x^T (G + lam I)^-1 x / x^T B x."""
    A = np.linalg.inv(G + lam * np.eye(G.shape[0]))
    return -np.einsum("ij,jk,ik->i", X, A, X) / np.einsum("ij,jk,ik->i", X, B, X)


def eta_estimate(public, lam, seed=5):
    """Excess variance of the calibrated form: a third of the public images builds B, most of the rest a Gram,
    500 held-out images are scored; eta = var(log ratio) / (2/(n1 - d) + 2/(n_r - d))."""
    d = public.shape[1]
    r = np.random.default_rng(seed).permutation(len(public))
    nr = len(public) // 3
    n1 = len(public) - nr - 500
    R, P1, T = public[r[:nr]], public[r[nr:nr + n1]], public[r[nr + n1:]]
    ev, U = spectrum(R)
    A = np.linalg.inv(P1.T @ P1 + lam * np.eye(d))
    B = calib_matrix(ev, U, n1, lam)
    q = np.einsum("ij,jk,ik->i", T, A, T) / np.einsum("ij,jk,ik->i", T, B, T)
    return float(np.var(np.log(q)) / (2 / (n1 - d) + 2 / (nr - d)))


def pg_predict(public, n, lam, eta, m_ref=None):
    """Predicted AUC of the calibrated attack; m_ref = None: the attacker's reference is `public` itself;
    m_ref = np.inf: an attacker with unlimited public images."""
    d = public.shape[1]
    m_ref = len(public) if m_ref is None else m_ref
    ev, U = spectrum(public)
    plug = public[:N_PLUG]
    h = np.einsum("ij,jk,ik->i", plug, calib_matrix(ev, U, n, lam), plug)
    s2 = eta * (2 / (n - d) + (0.0 if np.isinf(m_ref) else 2 / (m_ref - d)))
    return float(np.mean(norm.cdf(np.log1p(h) / np.sqrt(2 * s2))))


def rule_n_cal(public, etas, m_ref=None, target=TARGET, grid=None):
    """Smallest n (geometric grid up to 10^7) with predicted worst-over-LAMS_CAL AUC <= target."""
    grid = np.unique(np.round(np.geomspace(500, 1e7, 300)).astype(int)) if grid is None else grid
    f = lambda n: max(pg_predict(public, int(n), lam, etas[lam], m_ref) for lam in LAMS_CAL)  # noqa: E731
    if f(grid[-1]) > target:
        return None
    lo, hi = 0, len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if f(grid[mid]) <= target:
            hi = mid
        else:
            lo = mid + 1
    return int(grid[lo])


def measure(public, pool, n, lam, rng, n_eval=N_EVAL):
    """Calibrated and uncalibrated attack on a Gram of n pool images; n_eval members vs n_eval non-members."""
    ev, U = spectrum(public)
    idx = rng.permutation(len(pool))
    M, N = pool[idx[:n]], pool[idx[n:n + n_eval]]
    X = np.vstack([M[rng.choice(n, n_eval, replace=False)], N])
    lab = np.r_[np.ones(n_eval), np.zeros(n_eval)].astype(int)
    G = M.T @ M
    s = calibrated_scores(G, X, calib_matrix(ev, U, n, lam), lam)
    A = np.linalg.inv(G + lam * np.eye(G.shape[0]))
    return LL.auc(s, lab), LL.auc(-np.einsum("ij,jk,ik->i", X, A, X), lab)


# ---------------------------------------------------------------- parts
def features(flag):
    import decrypt_model_privacy as DMP
    return DMP.features(flag)


def run_law(flag, seed):
    F0, _ = features(flag)
    F = F0[np.random.default_rng(seed).permutation(len(F0))]
    public, pool = F[:N_PUBLIC], F[N_PUBLIC:]
    etas = {lam: eta_estimate(public, lam) for lam in LAMS_CAL + LAMS_DESC}
    out = {"dataset": flag, "seed": seed, "eta": {str(k): v for k, v in etas.items()}, "cells": []}
    for n in NS_LAW:
        if n + N_EVAL > len(pool):
            continue
        for lam in LAMS_CAL + LAMS_DESC:
            cal, raw = measure(public, pool, n, lam, np.random.default_rng([seed, n, int(lam * 1e4)]))
            out["cells"].append({"n": n, "lam": lam, "measured": cal, "measured_uncal": raw,
                                 "pg": pg_predict(public, n, lam, etas[lam]),
                                 "pg_inf": pg_predict(public, n, lam, etas[lam], np.inf),
                                 "p2": LL.p2_gram(public, public[:N_PLUG], n, lam), "primary": lam in LAMS_CAL})
    n_old = LL.rule_n(public, public[:N_PLUG])
    rec = {"n_star_old": n_old}
    if n_old is not None and n_old + N_EVAL <= len(pool):
        per = {}
        for lam in sorted(set(LL.LAMS) | set(LAMS_CAL)):
            per[str(lam)] = measure(public, pool, n_old, lam, np.random.default_rng([seed, 999, int(lam * 1e4)]))[0]
        rec.update(calibrated_at_n_star=per, calibrated_worst=max(per.values()))
    rec["n_star_cal_mref"] = rule_n_cal(public, etas)
    rec["n_star_cal_inf"] = rule_n_cal(public, etas, np.inf)
    out["rule"] = rec
    return out


def path_confirm_half():
    """Rows of the full PathMNIST training features that development never used: not among the 12 000 images
    of data/decrypt_model (matched by feature, cosine > 0.9999) and not in the development half of the rest."""
    X = np.load(PATH_FULL)["almaty_pathmnist_Xtr"].astype(np.float64)
    Fd = np.load(PATH_DEV)["F"]
    rows = np.concatenate([(Fd[i:i + 2000] @ X.T).argmax(1) for i in range(0, len(Fd), 2000)])
    assert np.einsum("ij,ij->i", Fd, X[rows]).min() > 0.9999 and len(np.unique(rows)) == len(Fd)
    rest = np.random.default_rng(2026).permutation(np.setdiff1d(np.arange(len(X)), rows))
    return X[rest[len(rest) // 2:]]


def run_large(seed, X):
    F = X[np.random.default_rng(seed).permutation(len(X))]
    lam = LAMS_CAL[0]
    eta = eta_estimate(F[:N_PUBLIC], lam)
    out = {"seed": seed, "eta": eta, "cells": []}
    for m_ref in MREFS_LARGE:
        public, pool = F[:m_ref], F[max(MREFS_LARGE):]
        for n in NS_LARGE:
            if n + N_EVAL_LARGE > len(pool):
                continue
            cal, raw = measure(public, pool, n, lam, np.random.default_rng([seed, n, m_ref]), N_EVAL_LARGE)
            out["cells"].append({"n": n, "m_ref": m_ref, "measured": cal, "measured_uncal": raw,
                                 "pg": pg_predict(public, n, lam, eta),
                                 "pg_inf": pg_predict(public, n, lam, eta, np.inf)})
    return out


def _matched_non(rng, y, mem, pool):
    out = []
    for c in np.unique(y[mem]):
        cand = pool[y[pool] == c]
        out.append(rng.choice(cand, min(int((y[mem] == c).sum()), len(cand)), replace=False))
    return np.concatenate(out)


def _tracing(groups, H, Y, X, yX, mu_p, Spi, lab):
    """Tracing of the own-class mean of each group against the public mean, whitened; max over groups."""
    best = np.full(len(X), -np.inf)
    for g in groups:
        C, N = H[g].T @ Y[g], Y[g].sum(0)
        m = C[:, yX] / np.maximum(N[yX], 1)
        s = np.einsum("md,de,em->m", X - mu_p, Spi, m - mu_p[:, None])
        best = np.maximum(best, np.where(N[yX] > 0, s, -np.inf))
    return LL.auc(best, lab)


def run_audit(flag, seed):
    F, y = features(flag)
    K = int(y.max()) + 1
    out = {"dataset": flag, "seed": seed, "cells": []}
    for M in MS_AUDIT:
        R = None if M is None else np.random.default_rng(1).normal(size=(F.shape[1], M)) / np.sqrt(F.shape[1])
        fmap = (lambda Z: Z) if R is None else (lambda Z, R=R: np.maximum(Z @ R, 0.0))
        for n in NS_AUDIT:
            rng = np.random.default_rng([seed, n, 0 if M is None else M])
            p = rng.permutation(len(y))
            cl, pub, pool = p[:n], p[n:n + N_PUBLIC], p[n + N_PUBLIC:]
            mem = rng.choice(cl, min(N_EVAL, n), replace=False)
            non = _matched_non(rng, y, mem, pool)
            H, Hp, X = fmap(F[cl]), fmap(F[pub]), fmap(F[np.r_[mem, non]])
            lab = np.r_[np.ones(len(mem)), np.zeros(len(non))].astype(int)
            yX = y[np.r_[mem, non]]
            dim = H.shape[1]
            G = H.T @ H
            cell = {"M": M, "n": n, "dim": dim, "members": len(mem)}
            if n < dim:                                              # range test, no reference data
                ev, E = np.linalg.eigh(G)
                Q = E[:, ev > 1e-9 * ev.max()]
                r = X - (X @ Q) @ Q.T
                cell["range"] = LL.auc(-np.sum(r * r, 1) / np.sum(X * X, 1), lab)
            if n > dim:                                              # calibrated leverage (full rank only)
                lam = 1e-4 * np.trace(Hp.T @ Hp) / len(Hp)
                evp, Up = spectrum(Hp)
                cell["leverage_cal"] = LL.auc(calibrated_scores(G, X, calib_matrix(evp, Up, n, lam), lam), lab)
            if M == 2048 and FEDRAN_R < n:                           # FedRAN rank-r summary (ViT setting)
                Vt = np.linalg.svd(H, full_matrices=False)[2][:FEDRAN_R]
                r = X - (X @ Vt.T) @ Vt
                cell["fedran_r512"] = LL.auc(-np.sum(r * r, 1) / np.sum(X * X, 1), lab)
            mu_p = Hp.mean(0)
            Spi = np.linalg.inv(np.cov(Hp.T) + 1e-3 * np.trace(np.cov(Hp.T)) / dim * np.eye(dim))
            Y = np.eye(K)[y[cl]]

            cell["sums_tracing"] = _tracing([np.arange(n)], H, Y, X, yX, mu_p, Spi, lab)
            cell["stsaE_tracing"] = _tracing(np.array_split(rng.permutation(n), KD), H, Y, X, yX, mu_p, Spi, lab)
            out["cells"].append(cell)
    return out


# ---------------------------------------------------------------- statistics
def _boot_mean(vals, groups, n_boot=5000, seed=0):
    """Mean and 95 % interval, bootstrap over cells stratified by group."""
    vals, groups = np.asarray(vals, float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in ug]
    bs = [np.mean(np.concatenate([vals[rng.choice(i, len(i))] for i in idx])) for _ in range(n_boot)]
    return float(vals.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def stats(paths):
    runs = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        runs[d["part"]] = d["runs"]
    out = {}
    if "law" in runs:
        law = runs["law"]
        # T1: calibrated attack at the earlier rule's n*, per dataset (seed mean), testable datasets only
        per = {}
        for r in law:
            if "calibrated_worst" in r["rule"]:
                per.setdefault(r["dataset"], []).append(r["rule"]["calibrated_worst"])
        t1 = {k: float(np.mean(v)) for k, v in per.items()}
        n_old = {}
        for r in law:
            n_old.setdefault(r["dataset"], []).append(r["rule"]["n_star_old"])
        out["T1_at_old_n_star"] = {"per_dataset": t1, "n_star_old": n_old,
                                   "supported": bool(len(t1) >= 2 and all(v >= 0.65 for v in t1.values()))}
        # T2: predictor accuracy on the primary cells (seed-averaged measured vs prediction per (dataset, n, lam))
        cells = {}
        for r in law:
            for c in r["cells"]:
                if c["primary"]:
                    cells.setdefault((r["dataset"], c["n"], c["lam"]), []).append((c["measured"], c["pg"]))
        err = [np.mean([p for _, p in v]) - np.mean([m for m, _ in v]) for v in cells.values()]
        grp = [k[0] for k in cells]
        mae, ci = _boot_mean(np.abs(err), grp)
        under = float(np.mean(np.array(err) >= -0.03))
        out["T2_predictor"] = {"cells": len(err), "mae": mae, "ci95": ci, "share_pred_ge_meas_minus_0.03": under,
                               "signed_mean": float(np.mean(err)),
                               "supported": bool(ci[1] <= 0.03 and under >= 0.9)}
        # descriptive: calibrated vs uncalibrated, P2 vs measured calibrated, lam = 1 cells, corrected rule
        desc = {}
        for r in law:
            for c in r["cells"]:
                k = f"{r['dataset']}|n{c['n']}|lam{c['lam']:g}"
                desc.setdefault(k, []).append([c["measured"], c["measured_uncal"], c["pg"], c["pg_inf"], c["p2"]])
        out["cells_mean"] = {k: dict(zip(["cal", "uncal", "pg", "pg_inf", "p2"], np.mean(v, 0).round(4).tolist()))
                             for k, v in desc.items()}
        out["rule_cal"] = {r["dataset"] + f"|{r['seed']}": {k: r["rule"].get(k) for k in
                           ("n_star_old", "n_star_cal_mref", "n_star_cal_inf")} for r in law}
        out["eta"] = {r["dataset"] + f"|{r['seed']}": r["eta"] for r in law}
    if "large" in runs:
        lg = runs["large"]
        cells = {}
        for r in lg:
            for c in r["cells"]:
                cells.setdefault((c["n"], c["m_ref"]), []).append((c["measured"], c["pg"], c["measured_uncal"]))
        tab = {f"n{k[0]}|mref{k[1]}": dict(zip(["cal", "pg", "uncal"], np.mean(v, 0).round(4).tolist()))
               for k, v in cells.items()}
        err = [abs(np.mean([p for _, p, _ in v]) - np.mean([m for m, _, _ in v])) for v in cells.values()]
        a20 = np.mean([m for m, _, _ in cells.get((20000, 9000), [(np.nan, 0, 0)])])
        out["T3_large_n"] = {"cells": tab, "mae": float(np.mean(err)), "max_err": float(np.max(err)),
                             "cal_n20000_mref9000": float(a20),
                             "supported": bool(np.mean(err) <= 0.04 and a20 >= 0.55)}
    if "audit" in runs:
        au = runs["audit"]
        rng_cells = [c["range"] for r in au for c in r["cells"] if "range" in c]
        fr = [c["fedran_r512"] for r in au for c in r["cells"] if "fedran_r512" in c and c["n"] == 1000]
        diff = [(c["stsaE_tracing"] - c["sums_tracing"], r["dataset"]) for r in au for c in r["cells"]]
        dm, dci = _boot_mean([d for d, _ in diff], [g for _, g in diff])
        out["A1_range_exact"] = {"runs": len(rng_cells), "min_auc": float(min(rng_cells)),
                                 "supported": bool(min(rng_cells) >= 0.999)}
        out["A2_fedran"] = {"runs": len(fr), "min_auc": float(min(fr)), "supported": bool(min(fr) >= 0.99)}
        out["A3_dummy_clients"] = {"cells": len(diff), "mean_diff": dm, "ci95": dci, "supported": bool(dci[0] > 0)}
        tab = {}
        for r in au:
            for c in r["cells"]:
                k = f"{r['dataset']}|{'raw' if c['M'] is None else 'RF' + str(c['M'])}|n{c['n']}"
                tab.setdefault(k, []).append({x: c[x] for x in ("range", "leverage_cal", "fedran_r512",
                                                                  "sums_tracing", "stsaE_tracing") if x in c})
        out["audit_cells"] = {k: {x: float(np.mean([d[x] for d in v])) for x in v[0]} for k, v in tab.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["law", "large", "audit"])
    ap.add_argument("--out")
    ap.add_argument("--datasets", default=",".join(CONFIRM))
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--stats", nargs="+")
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        print(json.dumps(res, indent=1))
        out = os.path.join(os.path.dirname(a.stats[0]), "gram_tracing_stats.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        return
    t0 = time.time()
    flags = a.datasets.split(",")
    runs = []
    if a.part == "law":
        seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else SEEDS_LAW
        for flag in flags:
            for s in seeds:
                runs.append(run_law(flag, s))
                r = runs[-1]["rule"]
                print(flag, s, "n*_old", r["n_star_old"], "cal@n*", r.get("calibrated_worst"), flush=True)
    elif a.part == "large":
        X = path_confirm_half()
        seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else SEEDS_LARGE
        for s in seeds:
            runs.append(run_large(s, X))
            print(s, [(c["n"], c["m_ref"], round(c["measured"], 3), round(c["pg"], 3)) for c in runs[-1]["cells"]],
                  flush=True)
    else:
        seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else SEEDS_AUDIT
        for flag in flags:
            for s in seeds:
                runs.append(run_audit(flag, s))
                print(flag, s, flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"part": a.part, "runs": runs, "seconds": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
