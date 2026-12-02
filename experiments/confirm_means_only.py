"""Confirmation of the means-only one-shot exchange on fresh test images (after review 8; protocol
results/deep_prompts/confirm_means_only_protocol.json, committed before any run).

Exchange: every clinic sends only its class sums C and counts n; its LDA takes the class means from the sum of all
clinics and the within-class covariance (shrinkage 0.1) from its own images; the Gram matrix never leaves a clinic.
References on the same clinics and test images: LDA alone (own sums only) and LDA from the full sums (method 2).
Leakage to a participating clinic (the last one): members = the others' last task, non-members = class-matched
unused validation images; the attack on the class sums (f.C_y, max_k f.mu_k, cosine to mu_y) and, for comparison,
the attack on the full sums (leverage and ridge loss, as in hybrid_privacy.py); worst AUC and permutation p.

Test images: a fifth pick of each official MedMNIST test split, outside the development, first and second
confirmatory, CT-planes and fourth-confirmation picks (1200 images; nothing has been computed on them).
Statistics: paired FAA difference, bootstrap over seeds and test images (Poisson weights shared by the methods of a
setting and by the sizes of a dataset), Holm over the primary hypotheses.

    python experiments/confirm_means_only.py --out results/deep_prompts/confirm_means_only.json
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

N_FRESH = 1200
DATASETS = {"tissue": "tissuemnist", "organ": "organamnist", "organc": "organcmnist", "organs": "organsmnist"}
REGIMES = ("n150_noniid", "n150_noniid_c10", "n1000")


def fresh5_pick(n_all, n_test):
    import deep_prompts as D
    used = np.union1d(np.random.default_rng(0).choice(n_all, min(800, n_all), replace=False),
                      D._confirm_pick(n_all, 800, 800))
    used = np.union1d(used, D._confirm2_pick(n_all, 1600))
    used = np.union1d(used, D._views_fresh_pick(n_all, 800))
    used = np.union1d(used, D._fresh4_pick(n_all, 1600))
    rest = np.setdiff1d(np.arange(n_all), used)
    if len(rest) < n_test:
        raise SystemExit(f"fresh5: only {len(rest)} unused test images left, {n_test} wanted")
    return np.sort(np.random.default_rng(5).choice(rest, n_test, replace=False))


def lda(cov_G, cov_C, cov_N, mean_C, mean_N, shrink=0.1):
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


def wfaa(ok, seg, w):
    num = np.bincount(seg, weights=ok * w)
    den = np.bincount(seg, weights=w)
    keep = den > 0
    return float(np.mean(num[keep] / den[keep]))


def main():
    import deep_prompts as D
    import hybrid_privacy as HP
    import torch
    from deep_prompts import SETUPS, cd_task, load_split
    from l2p_real import DEV, Backbone, _index_clients
    from prompt_privacy import class_matched

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import medmnist_images as MI

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(91, 101)))
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), help="for a code check only")
    ap.add_argument("--check", action="store_true",
                    help="code check on the development test images (no fresh image is touched)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D.TEST_SET = "dev" if a.check else "confirm"  # training and validation pools as in every confirmation
    bb = Backbone()
    runs = {}                                       # (dataset, regime) -> list of per-seed records
    for short, flag in ((k, DATASETS[k]) for k in a.datasets):
        # OrganC and OrganS are loaded only with the fourth confirmation's test set (training and validation pools are
        # the same); their test images are replaced below by the fresh pick, or used as they are in a code check
        D.TEST_SET = "fresh4" if flag in D.FRESH4.values() else ("dev" if a.check else "confirm")
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(flag)
        if not a.check:
            ds, n_all = MI.medmnist_split(flag, "test")
            idx = fresh5_pick(n_all, N_FRESH)
            Ite, yte = MI.images(flag, "test", idx, ds), ds.labels[idx].astype(np.int64).ravel()
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        Qtr = feature_map(bb.cls_features(Itr_g).double().cpu().numpy())
        Qte = feature_map(bb.cls_features(Ite_g).double().cpu().numpy())
        Qv = feature_map(bb.cls_features(Iv_g).double().cpu().numpy())
        data = {flag: (Itr_g, ytr, Ite_g, yte, None, None)}
        K = int(max(ytr.max(), yte.max())) + 1
        for reg in REGIMES:
            s = f"{short}_{reg}"
            if s not in SETUPS:
                continue
            for seed in a.seeds:
                clients = _index_clients(SETUPS[s], seed, a.tasks, data, incremental="data")
                n = len(clients)
                stats, last, own_test = [], [], []
                for cd, _ in clients:
                    rows, ys = [], []
                    for t in range(a.tasks):
                        r_, y_ = cd_task(cd, t)
                        rows.append(r_.cpu().numpy())
                        ys.append(y_.cpu().numpy())
                    F = Qtr[np.concatenate(rows)]
                    Y = np.eye(K)[np.concatenate(ys)]
                    stats.append((F.T @ F, F.T @ Y, Y.sum(0)))
                    last.append((Qtr[rows[-1]], ys[-1]))
                    own_test.append(np.concatenate([np.asarray(tk.X_test)[:, 0] for tk in cd.tasks]).astype(int))
                Gt, Ct, Nt = (sum(x[j] for x in stats) for j in range(3))
                ok = {"means": [], "alone": [], "full": []}
                segs, rows_ = [], []
                for i in range(n):
                    tr = own_test[i]
                    # the clinic's test images: the test rows its tasks hold (segments = task of the image)
                    seg = np.concatenate([np.full(len(np.asarray(tk.X_test)), t)
                                          for t, tk in enumerate(clients[i][0].tasks)]) + 100 * i
                    yt = np.concatenate([np.asarray(tk.global_classes)[tk.y_test] for tk in clients[i][0].tasks])
                    Ft = Qte[tr]
                    G_o, C_o, N_o = stats[i]
                    for name, (cG, cC, cN, mC, mN) in (("means", (G_o, C_o, N_o, Ct, Nt)),
                                                       ("alone", (G_o, C_o, N_o, C_o, N_o)),
                                                       ("full", (Gt, Ct, Nt, Ct, Nt))):
                        W, b = lda(cG, cC, cN, mC, mN)
                        ok[name].append((Ft @ W + b).argmax(1) == yt)
                    segs.append(seg)
                    rows_.append(tr)
                rec = {"seed": seed, "seg": np.unique(np.concatenate(segs), return_inverse=True)[1],
                       "rows": np.concatenate(rows_), **{k: np.concatenate(v) for k, v in ok.items()}}
                # leakage to the last clinic
                Fm = np.concatenate([last[j][0] for j in range(n - 1)])
                ym = np.concatenate([last[j][1] for j in range(n - 1)])
                non = class_matched(ym, yv, np.random.default_rng(60_000 + seed))
                Fn, yn = Qv[non], yv[non]
                Fc, yc = np.concatenate([Fm, Fn]), np.concatenate([ym, yn])
                lab = np.r_[np.ones(len(Fm)), np.zeros(len(Fn))].astype(int)
                # the participant decrypts the sum of every task separately: the attack uses the others' sums of
                # the last task (the one that holds the members), as the attack on the full sums does
                Yl = [np.eye(K)[last[j][1]] for j in range(n - 1)]
                C_x = sum(last[j][0].T @ Yl[j] for j in range(n - 1))
                N_x = np.maximum(sum(Yl[j].sum(0) for j in range(n - 1)), 1.0)
                mu = C_x / N_x[None, :]
                sc_means = [(Fc * C_x[:, yc].T).sum(1), (Fc @ mu).max(1),
                            (Fc * (mu / (np.linalg.norm(mu, axis=0, keepdims=True) + 1e-12))[:, yc].T).sum(1)]
                Fmem = np.concatenate([last[j][0] for j in range(n - 1)])
                lev, loss = HP.sums_scores(Fc, Fmem, ym, K, 1e-2, 0.0, np.random.default_rng(0), yc)
                sc_full = [lev, loss]
                pm, nm = HP.worst_auc_perm(sc_means, lab, seed=97_000 + seed)
                pf, nf = HP.worst_auc_perm(sc_full, lab, seed=98_000 + seed)
                rec.update({"auc_means": max(HP.auc_fast(x, lab) for x in sc_means), "p_means": pm, "null95_means": nm,
                            "auc_full": max(HP.auc_fast(x, lab) for x in sc_full), "p_full": pf,
                            "members": int(len(Fm)), "non_members": int(len(Fn))})
                runs.setdefault((short, reg), []).append(rec)
                print(f"{s} seed {seed}: means {wfaa(rec['means'], rec['seg'], np.ones(len(rec['seg']))):.4f} "
                      f"alone {wfaa(rec['alone'], rec['seg'], np.ones(len(rec['seg']))):.4f} "
                      f"full {wfaa(rec['full'], rec['seg'], np.ones(len(rec['seg']))):.4f}; leakage AUC class sums "
                      f"{rec['auc_means']:.3f} (p {pm:.3f}), full sums {rec['auc_full']:.3f}", flush=True)
    # bootstrap: seeds resampled, test images reweighted (one Poisson weight per test image of a dataset)
    rng = np.random.default_rng(0)
    families = {"P1 means-only vs alone, clinics of 150 images (3 and 10 clinics)":
                ("means", "alone", [k for k in runs if k[1] != "n1000"]),
                "P2 means-only vs alone, clinics of 1000 images": ("means", "alone", [k for k in runs if k[1] == "n1000"]),
                "secondary: means-only vs full sums, all settings": ("means", "full", list(runs)),
                "secondary: full sums vs alone, all settings": ("full", "alone", list(runs))}
    out = {"status": "confirmation (protocol confirm_means_only_protocol.json)", "n_test": N_FRESH, "families": {},
           "per_setting": {}, "leakage": {}}
    for label, (ma, mb, keys) in families.items():
        if not keys:
            continue
        point = [np.mean([wfaa(r[ma], r["seg"], np.ones(len(r["seg"]))) - wfaa(r[mb], r["seg"], np.ones(len(r["seg"])))
                          for r in runs[k]]) for k in keys]
        boot = np.empty((a.n_boot, len(keys)))
        n_img = {k[0]: 1 + max(int(r["rows"].max()) for kk in keys if kk[0] == k[0] for r in runs[kk]) for k in keys}
        for b in range(a.n_boot):
            w_ds = {ds_: rng.poisson(1.0, n_) for ds_, n_ in sorted(n_img.items())}
            for j, k in enumerate(keys):
                rs = runs[k]
                pick = rng.integers(0, len(rs), len(rs))
                boot[b, j] = np.mean([wfaa(rs[i][ma], rs[i]["seg"], w_ds[k[0]][rs[i]["rows"]])
                                      - wfaa(rs[i][mb], rs[i]["seg"], w_ds[k[0]][rs[i]["rows"]]) for i in pick])
        pooled = boot.mean(1)
        out["families"][label] = {"diff_pp": 100 * float(np.mean(point)),
                                  "ci95_pp": [100 * float(np.percentile(pooled, 2.5)),
                                              100 * float(np.percentile(pooled, 97.5))],
                                  "p": float(min(1.0, 2 * min((pooled <= 0).mean(), (pooled >= 0).mean()))),
                                  "settings_won": int(sum(x > 0 for x in point)), "settings": len(keys),
                                  "per_setting": {f"{k[0]}_{k[1]}": 100 * float(x) for k, x in zip(keys, point)}}
    prim = [k for k in out["families"] if k.startswith("P")]
    ps = sorted(prim, key=lambda k: out["families"][k]["p"])
    for i, k in enumerate(ps):
        out["families"][k]["p_holm"] = float(min(1.0, max(out["families"][kk]["p"] * (len(ps) - j)
                                                           for j, kk in enumerate(ps[:i + 1]))))
    for k, rs in runs.items():
        out["per_setting"][f"{k[0]}_{k[1]}"] = {m: 100 * float(np.mean([wfaa(r[m], r["seg"], np.ones(len(r["seg"])))
                                                                        for r in rs])) for m in ("means", "alone", "full")}
        out["leakage"][f"{k[0]}_{k[1]}"] = {
            "auc_means": float(np.mean([r["auc_means"] for r in rs])), "auc_full": float(np.mean([r["auc_full"] for r in rs])),
            "runs_p_below_005_means": int(sum(r["p_means"] < 0.05 for r in rs)), "runs": len(rs),
            "null95_means": float(np.mean([r["null95_means"] for r in rs])),
            "members": int(np.mean([r["members"] for r in rs]))}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["families"].items():
        print(f"{k}: {v['diff_pp']:+.2f} [{v['ci95_pp'][0]:+.2f}; {v['ci95_pp'][1]:+.2f}] p {v['p']:.4f}"
              + (f" Holm {v['p_holm']:.4f}" if "p_holm" in v else "") + f", {v['settings_won']}/{v['settings']}")


if __name__ == "__main__":
    main()
