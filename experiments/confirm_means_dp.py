"""The shared-means exchange under DP, measured with the tracing attack (after review 9).

For every clinic: working alone (own LDA on the features as they are); the full sums (method 2); the shared means
without DP (beta = 1, and beta chosen on own validation images); under DP at each budget: beta chosen on validation
images (dp<eps>), beta = 1 (dp<eps>_b1) and the inverse-variance weighting of own and others' means (dp<eps>_iv,
experiments/means_privacy.py). Feature spaces (--spaces): "d384" the features as they are, C and n released together
(sensitivity sqrt 2); "s384" the budget split between counts and class sums; "c384" also centred at the noisy mean of
all clinics' first-task images (the method); "c384k<k>" the others' sums released only in a noisy top-k principal
subspace; "h384" the frozen-feature sums of the hybrid under its DP (for the attack); "p<k>" a public random
projection. Budget accounting: budget().

Leakage to the last clinic: the tracing attack on the others' released last-task class sums with their earlier-task
sums as reference, whitened with the attacker's own covariance (shrinkage 0.5, primary; 0.1 and none reported),
TPR at 1 % FPR and permutation p of the primary score. Members: the others' last-task images; non-members: training
images that no clinic holds, class-matched to a subsample of the members. The attacker sees what is released.

--test fresh6: 1200 test images per dataset outside every earlier pick (confirmation); --test check: test images
already used (development of the method; their results are not a confirmation).

    python experiments/confirm_means_dp.py --test fresh6 --out results/deep_prompts/confirm_means_dp.json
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

import means_privacy as M  # noqa: E402

from core.analytic import feature_map  # noqa: E402
from core.dp_accountant import noise_for_epsilon  # noqa: E402

N_FRESH = 1200
DATASETS = {"tissue": "tissuemnist", "organ": "organamnist", "organc": "organcmnist", "organs": "organsmnist"}
REGIMES = ("n150_noniid", "n150_noniid_c10", "n1000")
N_TRAIN, N_VAL = 9000, 2400          # pools large enough for thirty clinics of 150 images (official splits)
DELTA = 1e-5


def fresh6_pick(n_all, n_test):
    import confirm_means_only as CMO
    import deep_prompts as D
    used = np.random.default_rng(0).choice(n_all, min(800, n_all), replace=False)
    for p in (D._confirm_pick(n_all, 800, 800), D._confirm2_pick(n_all, 1600), D._views_fresh_pick(n_all, 800),
              D._fresh4_pick(n_all, 1600), CMO.fresh5_pick(n_all, CMO.N_FRESH)):
        used = np.union1d(used, p)
    rest = np.setdiff1d(np.arange(n_all), used)
    if len(rest) < n_test:
        raise SystemExit(f"fresh6: only {len(rest)} unused test images left, {n_test} wanted")
    return np.sort(np.random.default_rng(6).choice(rest, n_test, replace=False))


def wfaa(ok, seg, w):
    num = np.bincount(seg, weights=ok * w)
    den = np.bincount(seg, weights=w)
    keep = den > 0
    return float(np.mean(num[keep] / den[keep]))


SIG_N, SIG_M, SIG_G = 5.0, 5.0, 3.0   # multipliers of the counts, the centring mean and the subspace estimate


def budget(z, space):
    """Noise multipliers (C, n, mean) for one image of unit norm whose release is (eps, delta)-DP as one Gaussian
    release of multiplier z (RDP adds 1/sigma^2 over the mechanisms an image enters). "d": C and n together,
    sensitivity sqrt 2; "s": the counts get SIG_N z, the class sums the rest; "c": also the centring mean (SIG_M z)."""
    if not np.isfinite(z) or z == 0.0:
        return z, z, z, z
    if space.startswith("d") or space.startswith("p"):
        return z * np.sqrt(2.0), z * np.sqrt(2.0), np.inf, np.inf
    if space.startswith("h"):   # the frozen-feature sums of the hybrid under DP: G, C and n, sensitivity sqrt 3
        return z * np.sqrt(3.0), z * np.sqrt(3.0), np.inf, np.inf
    sub = "k" in space
    rest = 1.0 - 1.0 / SIG_N ** 2 - (1.0 / SIG_M ** 2 if space.startswith("c") else 0.0) - (1.0 / SIG_G ** 2 if sub
                                                                                          else 0.0)
    return (z / np.sqrt(rest), SIG_N * z, (SIG_M * z if space.startswith("c") else np.inf),
            (SIG_G * z if sub else np.inf))


def centre(Q, m):
    """Features centred at m and normalised to unit length again (sensitivity of a class sum stays 1)."""
    return tuple((x - m) / (np.linalg.norm(x - m, axis=1, keepdims=True) + 1e-12) for x in Q)


def eval_space(Q, task_rows, own_rows, tests, vr, yv, Fc_idx, K, n, tasks, epses, seed, n_perm, HP, space="d384"):
    """Q = (Qtr, Qte, Qv) in one feature space; returns {variant: correctness per test image}, chosen betas and the
    attack results per budget. Space "c...": every clinic centres its features at the mean of all clinics' first-task
    images, released once with noise (exact without DP), so the space depends on the budget."""
    Qtr0 = Q[0]
    oks, betas, att = {}, {}, {}
    for eps in (None,) + tuple(epses):
        z = 0.0 if eps is None else noise_for_epsilon(1.0, 1, DELTA, eps)
        if space.startswith("h") and eps is not None:
            # as experiments/hybrid_privacy.py: half of the budget to the two sums of the hybrid (frozen and prompt
            # features), each a Gaussian release with multiplier sqrt 2 z(eps / 2)
            z = np.sqrt(2.0) * noise_for_epsilon(1.0, 1, DELTA, eps / 2)
        s_c, s_n, s_m, s_g = budget(z, space)
        rng = np.random.default_rng(1_000_000 + 1000 * seed + (0 if eps is None else int(round(eps * 10))))
        sd_c, sd_n, sd_m, sd_g = ((s_c / np.sqrt(n - 1), s_n / np.sqrt(n - 1), s_m / np.sqrt(n - 1),
                                   s_g / np.sqrt(n - 1)) if eps else (0, 0, 0, 0))
        n_rel = [[M.noisy(np.eye(K)[y].sum(0), sd_n, rng) for _, y in tl] for tl in task_rows]
        if space.startswith("c"):
            # the first-task images of every clinic: their feature sum (noise sd_m) over their count (n release)
            tot = sum(M.noisy(Qtr0[tl[0][0]].sum(0), sd_m, rng) for tl in task_rows)
            Qe = centre(Q, tot / max(1.0, float(sum(nr[0].sum() for nr in n_rel))))
        else:
            Qe = Q
        Qtr, Qte, Qv = Qe
        V = None
        if "k" in space:
            # the subspace: top eigenvectors of the first-task second moments of all clinics, released with noise
            G1 = sum(M.noisy_sym(Qtr[tl[0][0]].T @ Qtr[tl[0][0]], sd_g, rng) for tl in task_rows)
            V = M.top_subspace(G1, int(space.split("k")[1]))
        own = []
        for rows, ys in own_rows:
            F, Y = Qtr[rows], np.eye(K)[ys]
            own.append((F.T @ F, F.T @ Y, Y.sum(0)))
        Pr = np.eye(Qtr.shape[1]) if V is None else V
        reli = [[(M.noisy(Pr.T @ (Qtr[r].T @ np.eye(K)[y]), sd_c, rng), n_rel[j][t]) for t, (r, y) in enumerate(tl)]
                for j, tl in enumerate(task_rows)]
        if eps is None:
            Gt, Ct, Nt = (sum(x[j] for x in own) for j in range(3))
        for i in range(n):
            tr, seg, yt = tests[i]
            Ft = Qte[tr]
            G_o, C_o, N_o = own[i]
            Fv_, yv_ = Qv[vr[i]], yv[vr[i]]
            if eps is None:
                # working alone: own sums of the features as they are (no centring, nothing from the others)
                rows, ys = own_rows[i]
                F0, Y0 = Q[0][rows], np.eye(K)[ys]
                W, b = M.lda_from(M.within_cov(F0.T @ F0, F0.T @ Y0, Y0.sum(0), 0.1), F0.T @ Y0, Y0.sum(0))
                oks.setdefault("alone", []).append((Q[1][tr] @ W + b).argmax(1) == yt)
                W, b = M.lda_from(M.within_cov(Gt, Ct, Nt, 0.1), Ct, Nt)
                oks.setdefault("full", []).append((Ft @ W + b).argmax(1) == yt)
            C_x = sum(reli[j][t][0] for j in range(n) if j != i for t in range(tasks))
            N_x = sum(reli[j][t][1] for j in range(n) if j != i for t in range(tasks))
            n_min = 3.0 * sd_n * np.sqrt((n - 1) * tasks) if eps is not None else 0.0
            if eps is None:
                W, b = M.means_lda(G_o, C_o, N_o, C_x, N_x, 1.0, n_min, V)
                oks.setdefault("means", []).append((Ft @ W + b).argmax(1) == yt)
            beta = M.choose_beta(G_o, C_o, N_o, C_x, N_x, Fv_, yv_, n_min, V=V)
            W, b = M.means_lda(G_o, C_o, N_o, C_x, N_x, beta, n_min, V)
            key = "means_personal" if eps is None else f"dp{eps:g}"
            oks.setdefault(key, []).append((Ft @ W + b).argmax(1) == yt)
            betas.setdefault(key, []).append(beta)
            if eps is not None and V is None:
                # inverse-variance weighting of own and others' means (no validation images)
                W, b = M.iv_means_lda(G_o, C_o, N_o, C_x, N_x, s_c * np.sqrt(tasks), n_min)
                oks.setdefault(f"dp{eps:g}_iv", []).append((Ft @ W + b).argmax(1) == yt)
                W, b = M.shared_means_lda(G_o, C_o, N_o, C_x, N_x, 1.0, n_min)
                oks.setdefault(f"dp{eps:g}_b1", []).append((Ft @ W + b).argmax(1) == yt)
        # the tracing attack of the last clinic on what it receives (in this space)
        Fm_idx, non_idx, ym, ynon = Fc_idx
        Fc = np.concatenate([Qtr[Fm_idx], Qtr[non_idx]])
        if V is not None:          # the attacker works where the release lives
            Fc = Fc @ V
        yc = np.concatenate([ym, ynon])
        lab = np.r_[np.ones(len(Fm_idx)), np.zeros(len(non_idx))].astype(int)
        G_a, C_a, N_a = own[n - 1]
        if V is not None:
            G_a, C_a = V.T @ G_a @ V, V.T @ C_a
        Ss = {"w0.5": M.within_cov(G_a, C_a, N_a, 0.5), "w0.1": M.within_cov(G_a, C_a, N_a, 0.1), "plain": None}
        C_L = sum(reli[j][-1][0] for j in range(n - 1))
        N_L = sum(reli[j][-1][1] for j in range(n - 1))
        C_R = sum(reli[j][t][0] for j in range(n - 1) for t in range(tasks - 1))
        N_R = sum(reli[j][t][1] for j in range(n - 1) for t in range(tasks - 1))
        mu_L, m_R = C_L / np.maximum(N_L, 1.0)[None, :], C_R / np.maximum(N_R, 1.0)[None, :]
        sc = {k: M.tracing_scores(Fc, yc, mu_L, np.maximum(N_L, 1.0), m_R, np.maximum(N_R, 1.0), S)
              for k, S in Ss.items()}
        p_, n95 = HP.worst_auc_perm([sc["w0.5"]], lab, n_perm=n_perm, seed=99_000 + seed)
        from prompt_privacy import tpr_at
        att["none" if eps is None else f"{eps:g}"] = {**{f"auc_{k}": HP.auc_fast(v, lab) for k, v in sc.items()},
                                                      "tpr1_primary": float(tpr_at(sc["w0.5"], lab)),
                                                      "p_primary": p_, "null95": n95, "members": int(len(Fm_idx))}
    return {k: np.concatenate(v) for k, v in oks.items()}, betas, att


def main():
    import deep_prompts as D
    import hybrid_privacy as HP
    import torch
    from deep_prompts import SETUPS, cd_task, load_split, val_rows
    from l2p_real import DEV, Backbone, _index_clients

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import medmnist_images as MI

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", choices=["fresh6", "check"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 111)))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES))
    ap.add_argument("--spaces", nargs="+", default=["d384", "p64"])
    ap.add_argument("--eps", type=float, nargs="+", default=[2.0, 8.0, 16.0, 32.0])
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for _s in list(SETUPS):              # federations of more clinics of the same size: "<setup>_c<N>"
        if SETUPS[_s].get("kind") == "single" and "_c" not in _s:
            for _c in (20, 30, 50):
                SETUPS[f"{_s}_c{_c}"] = dict(SETUPS[_s], clinics=_c)
    bb = Backbone()
    runs = {}
    for short in a.datasets:
        flag = DATASETS[short]
        D.TEST_SET = "fresh4" if flag in D.FRESH4.values() else ("dev" if a.test == "check" else "confirm")
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(flag, n_train=N_TRAIN, n_val=N_VAL)
        if a.test == "fresh6":
            ds, n_all = MI.medmnist_split(flag, "test")
            idx = fresh6_pick(n_all, N_FRESH)
            Ite, yte = MI.images(flag, "test", idx, ds), ds.labels[idx].astype(np.int64).ravel()
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        base = tuple(feature_map(bb.cls_features(x).double().cpu().numpy()) for x in (Itr_g, Ite_g, Iv_g))
        spaces = {}
        for sp in a.spaces:
            if sp in ("d384", "s384", "c384", "h384") or sp.startswith("c384k"):
                spaces[sp] = base
            else:
                R = M.projection(base[0].shape[1], int(sp[1:]))
                spaces[sp] = tuple(M.project(x, R) for x in base)
        data = {flag: (Itr_g, ytr, Ite_g, yte, None, None)}
        K = int(max(ytr.max(), yte.max(), yv.max())) + 1
        for reg in a.regimes:
            s = f"{short}_{reg}"
            if s not in SETUPS:
                continue
            for seed in a.seeds:
                clients = _index_clients(SETUPS[s], seed, a.tasks, data, incremental="data")
                n = len(clients)
                vr = val_rows(clients, yv, seed)
                task_rows, own_rows, tests = [], [], []
                for i, (cd, _) in enumerate(clients):
                    tl = []
                    for t in range(a.tasks):
                        r_, y_ = cd_task(cd, t)
                        tl.append((r_.cpu().numpy(), y_.cpu().numpy()))
                    task_rows.append(tl)
                    own_rows.append((np.concatenate([x[0] for x in tl]), np.concatenate([x[1] for x in tl])))
                    tr = np.concatenate([np.asarray(tk.X_test)[:, 0] for tk in cd.tasks]).astype(int)
                    seg = np.concatenate([np.full(len(np.asarray(tk.X_test)), t)
                                          for t, tk in enumerate(cd.tasks)]) + 100 * i
                    yt = np.concatenate([np.asarray(tk.global_classes)[tk.y_test] for tk in cd.tasks])
                    tests.append((tr, seg, yt))
                # candidates: the others' last-task images (members) and, class by class in equal numbers,
                # training images that no clinic holds (non-members of the same split)
                mem_all = np.concatenate([task_rows[j][-1][0] for j in range(n - 1)])
                assert np.array_equal(np.concatenate([task_rows[j][-1][1] for j in range(n - 1)]), ytr[mem_all])
                pool = np.setdiff1d(np.arange(len(ytr)), np.concatenate([r for r, _ in own_rows]))
                Fm_idx, non = M.matched_candidates(mem_all, ytr[mem_all], pool, ytr[pool],
                                                   np.random.default_rng(60_000 + seed))
                ym = ytr[Fm_idx]
                rec = {"seed": seed, "n_clinics": n,
                       "seg": np.unique(np.concatenate([t[1] for t in tests]), return_inverse=True)[1],
                       "rows": np.concatenate([t[0] for t in tests]), "spaces": {}}
                for sp, Q in spaces.items():
                    oks, betas, att = eval_space(Q, task_rows, own_rows, tests, vr, yv, (Fm_idx, non, ym, ytr[non]),
                                                 K, n, a.tasks, a.eps, seed, a.n_perm, HP, sp)
                    rec["spaces"][sp] = {"ok": oks, "beta": betas, "attack": att}
                    w1 = np.ones(len(rec["seg"]))
                    print(f"{s} seed {seed} [{sp}]: " + " ".join(f"{v} {wfaa(o, rec['seg'], w1):.3f}"
                                                                for v, o in oks.items())
                          + " | tracing " + " ".join(
                              f"{e}:{x['auc_w0.5']:.3f}/{x['tpr1_primary']:.3f}(p {x['p_primary']:.3f})"
                              for e, x in att.items()), flush=True)
                runs.setdefault((short, reg), []).append(rec)
    # per-setting means and leakage summaries (statistics of a confirmation: experiments/means_dp_stats.py)
    out = {"test": a.test, "spaces": a.spaces, "eps": a.eps, "per_setting": {}}
    for k, rs in runs.items():
        name = f"{k[0]}_{k[1]}"
        out["per_setting"][name] = {}
        for sp in a.spaces:
            o1 = {v: 100 * float(np.mean([wfaa(r["spaces"][sp]["ok"][v], r["seg"], np.ones(len(r["seg"])))
                                          for r in rs])) for v in rs[0]["spaces"][sp]["ok"]}
            at = {e: {"auc_w0.5": float(np.mean([r["spaces"][sp]["attack"][e]["auc_w0.5"] for r in rs])),
                      "auc_w0.1": float(np.mean([r["spaces"][sp]["attack"][e]["auc_w0.1"] for r in rs])),
                      "auc_plain": float(np.mean([r["spaces"][sp]["attack"][e]["auc_plain"] for r in rs])),
                      "tpr1_primary": float(np.mean([r["spaces"][sp]["attack"][e]["tpr1_primary"] for r in rs])),
                      "runs_p_below_005": int(sum(r["spaces"][sp]["attack"][e]["p_primary"] < 0.05 for r in rs)),
                      "auc_runs": [r["spaces"][sp]["attack"][e]["auc_w0.5"] for r in rs],
                      "tpr1_runs": [r["spaces"][sp]["attack"][e]["tpr1_primary"] for r in rs],
                      "runs": len(rs)} for e in rs[0]["spaces"][sp]["attack"]}
            bm = {v: float(np.mean([b_ for r in rs for b_ in r["spaces"][sp]["beta"].get(v, [])]))
                  for v in rs[0]["spaces"][sp]["beta"]}
            out["per_setting"][name][sp] = {"faa": o1, "attack": at, "beta_mean": bm}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    # per-image correctness for the statistics
    np.savez_compressed(os.path.splitext(a.out)[0] + "_runs.npz",
                        **{f"{k[0]}_{k[1]}|{r['seed']}|{sp}|{v}": o
                           for k, rs in runs.items() for r in rs for sp in a.spaces
                           for v, o in r["spaces"][sp]["ok"].items()},
                        **{f"{k[0]}_{k[1]}|{r['seed']}|seg": r["seg"] for k, rs in runs.items() for r in rs},
                        **{f"{k[0]}_{k[1]}|{r['seed']}|rows": r["rows"] for k, rs in runs.items() for r in rs})


if __name__ == "__main__":
    main()
