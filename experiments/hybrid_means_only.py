"""A different one-shot exchange (post hoc, review 8): share only the class sums, keep the Gram matrix private.

The leakage to a participating clinic comes mostly from the decrypted Gram matrix G of the others (a leverage score
separates members from non-members, Section 4.7). In this protocol every clinic sends only C = sum f y^T and the
class counts n (3 080 values for eight classes instead of 77 000, one ciphertext instead of 19); its LDA takes the
class means from the sum of all clinics and the within-class covariance from its own data only. The participant then
sees the others' class sums, not their Gram matrix. Optionally DP noise is added to C and n alone (sensitivity sqrt 2
for a unit feature; the whole budget, one release per task on disjoint images), which is far less noise than for G.

Evaluated on the frozen features of the stored runs (no retraining): for every clinic, FAA of this LDA, of LDA alone
and of LDA from the full sums (method 2); the attack of the last clinic on the others' last task (members) against
class-matched unused validation images (non-members) as in hybrid_privacy.py --design full, with scores from the
others' class sums: f . C_y (label-aware) and max_k f . mu_k (label-free), worst AUC and permutation p.

    python experiments/hybrid_means_only.py --out results/deep_prompts/hybrid_means_only.json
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

from core.analytic import feature_map  # noqa: E402
from core.dp_accountant import noise_for_epsilon  # noqa: E402

SOURCES = {"blood_n1000": "scores_hybrid_privacy_full_noisefix", "blood_n150_noniid": "scores_hybrid_privacy_full_noisefix",
           "path_n150_noniid": "scores_hybrid_privacy_full_noisefix",
           "blood_n150_noniid_c10": "scores_hybrid_privacy_dp_tuned", "path_n150_noniid_c10": "scores_hybrid_privacy_dp_tuned"}


def lda(cov_G, cov_C, cov_N, mean_C, mean_N, shrink=0.1):
    """LDA with the within-class covariance from (cov_G, cov_C, cov_N) and the class means from (mean_C, mean_N)."""
    d = cov_G.shape[0]
    okc = cov_N > 0.5
    mu_c = cov_C / np.where(okc, cov_N, 1.0)[None, :]
    mu_c[:, ~okc] = 0.0
    Sw = cov_G - (mu_c * np.where(okc, cov_N, 0.0)[None, :]) @ mu_c.T
    cov = Sw / max(1.0, cov_N[okc].sum() - okc.sum())
    cov = (1.0 - shrink) * cov + (shrink * np.trace(cov) / d) * np.eye(d)
    ok = mean_N > 0.5
    mu = mean_C / np.where(ok, mean_N, 1.0)[None, :]
    mu[:, ~ok] = 0.0
    W = np.linalg.solve(cov, mu)
    b = -0.5 * np.einsum("dk,dk->k", mu, W)
    b[~ok] = -np.inf
    return W, b


def faa(d, pred):
    ok = pred == d["test_y"]
    seg = d["test_clinic"].astype(int) * 100 + d["test_task"].astype(int)
    return float(np.mean([ok[seg == s].mean() for s in np.unique(seg)]))


def main():
    import deep_prompts
    import hybrid_privacy as HP
    import torch
    from deep_prompts import SETUPS, cd_task, load_split
    from l2p_real import DEV, Backbone, _index_clients
    from prompt_privacy import class_matched

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setups", nargs="+", default=list(SOURCES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[81, 82, 83])
    ap.add_argument("--eps", type=float, nargs="*", default=[8.0])
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    deep_prompts.TEST_SET = "confirm"
    bb = Backbone()
    data, val = {}, {}
    for fl in sorted({SETUPS[s]["flag"] for s in a.setups}):
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(fl)
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        data[fl] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        val[fl] = (Iv_g, yv, bb.cls_features(Iv_g))
    out = {}
    for s in a.setups:
        fl = SETUPS[s]["flag"]
        Qtr, Qte, Qv = data[fl][4], data[fl][5], val[fl][2]
        for seed in a.seeds:
            d = dict(np.load(os.path.join(ROOT, "results", "deep_prompts", SOURCES[s],
                                          f"{s}_eps_none_seed_{seed}.npz")))
            K = d["test_head"].shape[1]
            clients = _index_clients(SETUPS[s], seed, a.tasks, data, incremental="data")
            n = len(clients)
            stats, last = [], []
            for cd, _ in clients:
                rows, ys = [], []
                for t in range(a.tasks):
                    r_, y_ = cd_task(cd, t)
                    rows.append(r_)
                    ys.append(y_)
                F = feature_map(Qtr[torch.cat(rows)].double().cpu().numpy())
                y = torch.cat(ys).cpu().numpy()
                Y = np.eye(K)[y]
                stats.append((F.T @ F, F.T @ Y, Y.sum(0)))
                last.append((feature_map(Qtr[rows[-1]].double().cpu().numpy()), ys[-1].cpu().numpy()))
            Ct = sum(x[1] for x in stats)
            Nt = sum(x[2] for x in stats)
            Gt = sum(x[0] for x in stats)
            # every clinic's test features
            Ft = {}
            for i in range(n):
                m = d["test_clinic"] == i
                Ft[i] = (m, feature_map(Qte[torch.from_numpy(d["test_row"][m].astype(np.int64)).to(DEV)]
                                        .double().cpu().numpy()))
            # members: the last task of every clinic but the attacker (the last clinic); non-members: unused
            # validation images with the same class mix (as in hybrid_privacy.py --design full)
            Fm = np.concatenate([last[i][0] for i in range(n - 1)])
            ym = np.concatenate([last[i][1] for i in range(n - 1)])
            non = class_matched(ym, val[fl][1], np.random.default_rng(60_000 + seed))
            Fn = feature_map(Qv[torch.from_numpy(non).to(DEV)].double().cpu().numpy())
            yn = val[fl][1][non]
            Fc, yc = np.concatenate([Fm, Fn]), np.concatenate([ym, yn])
            lab = np.r_[np.ones(len(Fm)), np.zeros(len(Fn))].astype(int)
            for eps in [None] + list(a.eps):
                rng = np.random.default_rng(90_000 + seed)
                noisy = []
                for i in range(n):           # every clinic's released [C, n], with its share of the noise under DP
                    v = np.concatenate([stats[i][1].reshape(-1), stats[i][2]])
                    if eps is not None:
                        z = noise_for_epsilon(1.0, 1, a.delta, eps)
                        v = v + rng.normal(0.0, z * np.sqrt(2.0) / np.sqrt(n - 1), v.shape)
                    noisy.append(v)
                tot = sum(noisy)
                pred_m, pred_a, pred_f = (np.zeros(len(d["test_y"]), dtype=int) for _ in range(3))
                for i in range(n):
                    G_o, C_o, N_o = stats[i]
                    oth = tot - noisy[i]
                    C_x, N_x = oth[:-K].reshape(-1, K), np.maximum(oth[-K:], 0.0)
                    m, F_ = Ft[i]
                    W, b = lda(G_o, C_o, N_o, C_o + C_x, N_o + N_x)
                    pred_m[m] = (F_ @ W + b).argmax(1)
                    W, b = lda(G_o, C_o, N_o, C_o, N_o)
                    pred_a[m] = (F_ @ W + b).argmax(1)
                    W, b = lda(Gt, Ct, Nt, Ct, Nt)
                    pred_f[m] = (F_ @ W + b).argmax(1)
                # the attacker decrypts the sum of every task separately and attacks the others' sums of the last
                # task, which holds the members (until 02.12 01:05 the attack used the sums over all tasks, which
                # dilutes the members and favours the protocol)
                rng_a = np.random.default_rng(91_000 + seed)
                oth = np.zeros(K * Qtr.shape[1] + K)
                for j in range(n - 1):
                    Yl = np.eye(K)[last[j][1]]
                    v = np.concatenate([(last[j][0].T @ Yl).reshape(-1), Yl.sum(0)])
                    if eps is not None:
                        z = noise_for_epsilon(1.0, 1, a.delta, eps)
                        v = v + rng_a.normal(0.0, z * np.sqrt(2.0) / np.sqrt(n - 1), v.shape)
                    oth = oth + v
                C_x, N_x = oth[:-K].reshape(-1, K), np.maximum(oth[-K:], 1.0)
                mu = C_x / N_x[None, :]
                s_lab = (Fc * C_x[:, yc].T).sum(1)
                s_free = (Fc @ mu).max(1)
                s_cos = (Fc * (mu / (np.linalg.norm(mu, axis=0, keepdims=True) + 1e-12))[:, yc].T).sum(1)
                scores = [s_lab, s_free, s_cos]
                aucs = [HP.auc_fast(x, lab) for x in scores]
                p_, n95 = HP.worst_auc_perm(scores, lab, seed=95_000 + seed)
                key = f"{s}|means_only|eps={'none' if eps is None else f'{eps:g}'}|seed={seed}"
                out[key] = {"FAA_means_only": faa(d, pred_m), "FAA_alone": faa(d, pred_a), "FAA_full_sums": faa(d, pred_f),
                            "worst_auc": max(aucs), "aucs": aucs, "perm_p": p_, "null95": n95,
                            "members": int(len(Fm)), "non_members": int(len(Fn)), "n_clinics": n,
                            "values_per_release": int(K * Qtr.shape[1] + K)}
                print(f"{key}: means only {out[key]['FAA_means_only']:.4f} alone {out[key]['FAA_alone']:.4f} "
                      f"full sums {out[key]['FAA_full_sums']:.4f}; worst AUC {max(aucs):.3f} (p {p_:.3f})", flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
