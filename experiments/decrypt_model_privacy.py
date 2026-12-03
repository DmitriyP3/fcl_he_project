#!/usr/bin/env python3
"""What to decrypt: the leakage to a participating clinic when the clinics decrypt the summed statistics (R0, the
method of the paper) or only the classifier solved from them under encryption (R1, a masked solve).

Method 2 per task: every clinic encrypts its sums G = sum f f^T, C = sum f y^T and class counts n; the server adds
the ciphertexts. In R0 the clinics decrypt the sums of every task; a participant subtracts its own part and holds
the others' sums. In R1 the cumulative sums stay encrypted at the server and, after every task, the clinics obtain
only the LDA model of all data so far (shrinkage 0.1 towards (tr/d) I, equal priors), by a masked solve:
    released in the clear: the class counts N_t (K values) and the scalar tau_t = tr(Sw_t)/d (shrinkage target);
    a = (1 - s) / (N - K), c = s tau, A = a G + c I (linear in the encrypted G);
    the server multiplies Enc(A) and Enc(mu) (mu = C diag(1/N), plaintext scaling) by its secret random R and the
    clinics decrypt M = R A and V = R mu; W1 = M^-1 V = A^-1 mu;
    the K x K matrix mu^T W1 is computed under encryption (plaintext W1) and decrypted; Woodbury gives the LDA weights
    W = W1 (I - a diag(N) mu^T W1)^-1 and the biases b = -diag(mu^T W) / 2 (K values, also under encryption).
This is the same LDA as core.analytic.lda_weights (checked in every run). The attacker of R1 sees W_t, b_t, N_t,
tau_t, M_t and V_t of every task.

Scenarios: new patients (every clinic's images shuffled and cut into three tasks) and new classes (the classes split
into three groups, one per task). Attacker: the last clinic. Members: the other clinics' last-task images; non-members:
images of the same pool that no clinic holds, class-matched (experiments/means_privacy.matched_candidates).

Attacks on R0 (as in the paper): lev = -f^T (G_L + 0.01 I)^-1 f on the others' last-task sums; ridgeloss = minus the
squared error of the ridge model from them; trace_w05 / trace_w01 / trace_plain = the tracing attack
(means_privacy.tracing_scores) on their last-task class means with their earlier tasks as reference, whitened with
the attacker's own covariance (shrinkage 0.5 / 0.1) or not.
Attacks on R1 (every one with the sign that marks members, fixed in advance):
  loss       minus the cross-entropy of the final model;      drop: loss of the model after task T-1 minus after T
  reldrop    drop / (loss after T-1);                          combo: z(drop) + z(-loss)
  lira       offline LiRA: (mean - loss) / sd of the candidate's loss under 8 LDA models fitted on random halves of
             the attacker's own images
  trace_est_w05 / trace_est_plain  tracing on class means reconstructed as mu_t = Sigma_hat_t W_t (Sigma_hat_t the
             attacker's own shrunk within-class covariance up to task t), the others' sums = N_t mu_t - own sums
  wdiff_own / wdiff_est   (f - m)^T (W_T - W_{T-1})_y, m the attacker's own or estimated class mean (the weight change
             is a mean change whitened by the true pooled covariance); the same divided by |f - m| (wdiffn_*)
  dscore     change of the candidate's own-class score minus the mean change over classes
  mask_w05 / mask_plain   tracing as trace_est, with A_t estimated from the decrypted masked matrix,
             A_hat = (M^T M / d)^(1/2), and Sigma_hat_t = (A_hat - c I + a mu diag(N) mu^T) / a
Reported but not counted in the worst case (the attacker cannot have it): trace_oracle = tracing on the means from
the true pooled covariance. worst_R0 / worst_R1 = the largest AUC over the counted attacks; worst_R1_nomask = without
mask_* (D2). A permutation p of worst_R1 (labels permuted, maximum over the counted attacks) is reported too.

Features: the frozen ViT-Small [CLS] tokens (FCL_PROFILE=v2) of a fixed random pick of training images per dataset,
cached in data/decrypt_model/ (the test images are not used: in R1 the model is the same as in R0, so the accuracy is
unchanged by construction; exactness under threshold CKKS is checked separately, experiments/masked_solve_check.py).

    FCL_PROFILE=v2 python experiments/decrypt_model_privacy.py --out results/deep_prompts/decrypt_model.json
    python experiments/decrypt_model_privacy.py --stats results/deep_prompts/decrypt_model.json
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

from core.analytic import feature_map, lda_weights  # noqa: E402

DATASETS = ("tissuemnist", "organamnist", "organcmnist", "organsmnist", "dermamnist", "octmnist")
N_PICK = 12000          # training images per dataset (all of them if fewer)
PICK_SEED = 20261203
SHRINK = 0.1
# name: (clinics, images per clinic, non-IID, new classes); PRIMARY enter D1 and D2, the rest are secondary
REGIMES = {"n1000": (3, 1000, False, False), "n150_noniid": (3, 150, True, False), "n150_c10": (10, 150, True, False),
           "cls_n1000": (3, 1000, False, True), "cls_n150_noniid": (3, 150, True, True),
           "n150_c50": (50, 150, True, False)}
PRIMARY = ("n1000", "n150_noniid", "n150_c10", "cls_n1000", "cls_n150_noniid")
R0_ATTACKS = ("lev", "ridgeloss", "trace_w05", "trace_w01", "trace_plain")
R1_MODEL_ATTACKS = ("loss", "drop", "reldrop", "combo", "lira", "trace_est_w05", "trace_est_plain", "wdiff_own",
                    "wdiff_est", "wdiffn_own", "wdiffn_est", "dscore")
R1_MASK_ATTACKS = ("mask_w05", "mask_plain")
TASKS = 3


def auc(score, lab):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = int(lab.sum())
    n0 = len(lab) - n1
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ce(F, y, W, b):
    S = F @ W + np.where(np.isfinite(b), b, -1e3)
    S = S - S.max(1, keepdims=True)
    return -(S[np.arange(len(y)), y] - np.log(np.exp(S).sum(1)))


def sums(F, y, K):
    Y = np.eye(K)[y]
    return F.T @ F, F.T @ Y, Y.sum(0)


def masked_lda(G, C, N, R, s=SHRINK):
    """The masked solve of R1 in plaintext arithmetic: returns (W, b, released) with released = (tau, M, V)."""
    d, K = C.shape
    ok = N > 0.5
    mu = C / np.where(ok, N, 1.0)[None, :]
    mu[:, ~ok] = 0.0
    n_tot, k_ok = N[ok].sum(), ok.sum()
    tau = (np.trace(G) - (np.sum(C[:, ok] ** 2, 0) / N[ok]).sum()) / max(1.0, n_tot - k_ok) / d
    a, c = (1.0 - s) / max(1.0, n_tot - k_ok), s * tau
    A = a * G + c * np.eye(d)
    Mm, V = R @ A, R @ mu
    W1 = np.linalg.solve(Mm, V)
    W = W1 @ np.linalg.inv(np.eye(K) - a * np.diag(np.where(ok, N, 0.0)) @ (mu.T @ W1))
    b = -0.5 * np.einsum("dk,dk->k", mu, W)
    b[~ok] = -np.inf
    return W, b, (tau, a, c, Mm)


def make_fed(y, n_clin, n_img, noniid, rng, K):
    """Clinics of n_img images from disjoint pools; non-IID class shares 0.8 Dir(0.3) + 0.2/K, at least 3 per class
    (as many as the pool has)."""
    pools = [list(rng.permutation(np.where(y == k)[0])) for k in range(K)]
    share = np.bincount(y, minlength=K) / len(y)
    out = []
    for _ in range(n_clin):
        p = 0.8 * rng.dirichlet(0.3 * np.ones(K)) + 0.2 / K if noniid else share
        avail = np.array([len(q) for q in pools])
        cnt = np.minimum(np.maximum(np.floor(p * n_img).astype(int), 3 if noniid else 0), avail)
        while cnt.sum() < n_img:
            free = (cnt < avail)
            if not free.any():
                raise ValueError("pool exhausted")
            q = p * free
            cnt[rng.choice(K, p=q / q.sum())] += 1
        while cnt.sum() > n_img:
            j = rng.choice(np.where(cnt > (3 if noniid else 0))[0])
            cnt[j] -= 1
        idx = np.concatenate([[pools[k].pop() for _ in range(cnt[k])] for k in range(K)]).astype(int)
        out.append(rng.permutation(idx))
    return out


def run(F, y, K, n_clin, n_img, noniid, newcls, seed, n_perm=500):
    rng = np.random.default_rng(seed)
    clinics = make_fed(y, n_clin, n_img, noniid, rng, K)
    if newcls:
        groups = np.array_split(np.random.default_rng(1000 + seed).permutation(K), TASKS)
        T = [[c[np.isin(y[c], g)] for g in groups] for c in clinics]
    else:
        T = [np.array_split(c, TASKS) for c in clinics]
    pool = np.setdiff1d(np.arange(len(y)), np.concatenate(clinics))
    a_ = n_clin - 1
    mem_all = np.concatenate([T[j][-1] for j in range(a_)])
    mem, non = M.matched_candidates(mem_all, y[mem_all], pool, y[pool], np.random.default_rng(7000 + seed))
    Fc, yc = np.concatenate([F[mem], F[non]]), np.concatenate([y[mem], y[non]])
    lab = np.r_[np.ones(len(mem)), np.zeros(len(non))].astype(int)
    st = [[sums(F[T[i][t]], y[T[i][t]], K) for t in range(TASKS)] for i in range(n_clin)]

    def cum(who, upto):
        return tuple(sum(st[i][t][j] for i in who for t in range(upto)) for j in range(3))

    d = F.shape[1]
    sc = {}
    # ---------------- R0: the decrypted sums
    others = range(a_)
    GL, CL, NL = (sum(st[i][TASKS - 1][j] for i in others) for j in range(3))
    GR, CR, NR = cum(others, TASKS - 1)
    Ainv = np.linalg.inv(GL + 0.01 * np.eye(d))
    sc["lev"] = -np.einsum("ij,jk,ik->i", Fc, Ainv, Fc)
    sc["ridgeloss"] = -((Fc @ (Ainv @ CL) - np.eye(K)[yc]) ** 2).sum(1)
    own_all = cum([a_], TASKS)
    Ss = {"w05": M.within_cov(*own_all, 0.5), "w01": M.within_cov(*own_all, 0.1), "plain": None}
    muL, mR = CL / np.maximum(NL, 1)[None], CR / np.maximum(NR, 1)[None]
    for k, S in Ss.items():
        sc[f"trace_{k}"] = M.tracing_scores(Fc, yc, muL, np.maximum(NL, 1), mR, np.maximum(NR, 1), S)
    # ---------------- R1: only the model after every task (masked solve)
    models, Ns, rel, covs = [], [], [], []
    max_dev = 0.0
    for t in range(1, TASKS + 1):
        G, C, N = cum(range(n_clin), t)
        R = np.random.default_rng(10_000 * seed + t).normal(size=(d, d))
        W, b, r_ = masked_lda(G, C, N, R)
        W_ref, b_ref = lda_weights(G, C, N, shrink=SHRINK)
        max_dev = max(max_dev, float(np.abs(W - W_ref).max() / np.abs(W_ref).max()))
        models.append((W, b))
        Ns.append(N)
        rel.append(r_)
        tau, a, c, _ = r_
        ok = N > 0.5
        mu = C / np.where(ok, N, 1.0)[None]
        mu[:, ~ok] = 0
        covs.append((G - (mu * np.where(ok, N, 0)[None]) @ mu.T) * a + c * np.eye(d))   # true shrunk pooled cov
    (W3, b3), (W2, b2) = models[-1], models[-2]
    l3, l2 = ce(Fc, yc, W3, b3), ce(Fc, yc, W2, b2)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)  # noqa: E731
    sc["loss"], sc["drop"] = -l3, l2 - l3
    sc["reldrop"] = (l2 - l3) / (l2 + 1e-3)
    sc["combo"] = z(l2 - l3) + z(-l3)
    own = np.concatenate(T[a_])
    rr = np.random.default_rng(20_000 + seed)
    refs = []
    for _ in range(8):
        sub = rr.choice(own, max(len(own) // 2, 2 * K), replace=False)
        refs.append(ce(Fc, yc, *lda_weights(*sums(F[sub], y[sub], K), shrink=SHRINK)))
    refs = np.minimum(np.array(refs), 50.0)
    sc["lira"] = (refs.mean(0) - l3) / (refs.std(0) + 1e-6)

    def trace_from(cov_list, tag):
        Cp = [cov_list[t] @ models[t][0] * Ns[t][None] for t in range(TASKS)]
        Co = [Cp[t] - cum([a_], t + 1)[1] for t in range(TASKS)]
        No = [Ns[t] - cum([a_], t + 1)[2] for t in range(TASKS)]
        CLh, NLh = Co[-1] - Co[-2], No[-1] - No[-2]
        mLh, mRh = CLh / np.maximum(NLh, 1)[None], Co[-2] / np.maximum(No[-2], 1)[None]
        for nm, S in (("w05", Ss["w05"]), ("plain", None)):
            sc[f"{tag}_{nm}"] = M.tracing_scores(Fc, yc, mLh, np.maximum(NLh, 1), mRh, np.maximum(No[-2], 1), S)

    trace_from([M.within_cov(*cum([a_], t + 1), SHRINK) for t in range(TASKS)], "trace_est")
    trace_from(covs, "trace_oracle")
    from scipy.linalg import sqrtm
    est_mask = []
    for t in range(TASKS):
        tau, a, c, Mm = rel[t]
        A_hat = np.real(sqrtm(Mm.T @ Mm / d))
        # Sigma = A - a mu diag(N) mu^T + ..., and the attacker's model of Sigma_shrunk = A - a mu diag(N) mu^T;
        # mu is unknown, so its own estimate Sigma_hat W gives mu: one fixed-point step from the own covariance
        mu_h = M.within_cov(*cum([a_], t + 1), SHRINK) @ models[t][0]
        est_mask.append(A_hat - a * (mu_h * Ns[t][None]) @ mu_h.T)
    trace_from(est_mask, "mask")
    dW = (W3 - W2)[:, yc].T
    m_own = (own_all[1] / np.maximum(own_all[2], 1)[None])[:, yc].T
    m_est = (M.within_cov(*cum([a_], TASKS - 1), SHRINK) @ W2)[:, yc].T
    for nm, mref in (("own", m_own), ("est", m_est)):
        A_ = Fc - mref
        s_ = np.einsum("ij,ij->i", A_, dW)
        sc[f"wdiff_{nm}"] = s_
        sc[f"wdiffn_{nm}"] = s_ / (np.linalg.norm(A_, axis=1) + 1e-12)
    dS = Fc @ (W3 - W2) + np.where(np.isfinite(b3 - b2), b3 - b2, 0.0)
    sc["dscore"] = dS[np.arange(len(yc)), yc] - dS.mean(1)

    out = {k: auc(v, lab) for k, v in sc.items()}
    out["worst_R0"] = max(out[k] for k in R0_ATTACKS)
    out["worst_R1"] = max(out[k] for k in R1_MODEL_ATTACKS + R1_MASK_ATTACKS)
    out["worst_R1_nomask"] = max(out[k] for k in R1_MODEL_ATTACKS)
    prng = np.random.default_rng(30_000 + seed)
    obs, null = out["worst_R1"], []
    names = R1_MODEL_ATTACKS + R1_MASK_ATTACKS
    for _ in range(n_perm):
        p_ = prng.permutation(lab)
        null.append(max(auc(sc[k], p_) for k in names))
    out["worst_R1_p"] = float((1 + np.sum(np.array(null) >= obs - 1e-12)) / (n_perm + 1))
    out["worst_R1_null95"] = float(np.quantile(null, 0.95))
    from prompt_privacy import tpr_at
    out["tpr1_worst_R0"] = float(max(tpr_at(sc[k], lab) for k in R0_ATTACKS))
    out["tpr1_worst_R1"] = float(max(tpr_at(sc[k], lab) for k in names))
    out["members"] = int(len(mem))
    out["masked_vs_lda_max_rel_dev"] = max_dev
    return out


def features(flag):
    """Unit-norm frozen ViT-Small [CLS] features of a fixed pick of training images (cached)."""
    from core.profile import FEATURE_DIM, PROFILE
    if PROFILE != "v2" or FEATURE_DIM != 384:
        raise SystemExit("run with FCL_PROFILE=v2 (ViT-Small, 224x224)")
    path = os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train_v2.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["F"].astype(np.float64), z["y"].astype(int)
    import torch
    from l2p_real import DEV, Backbone
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import medmnist_images as MI
    ds, n_all = MI.medmnist_split(flag, "train")
    idx = np.sort(np.random.default_rng(PICK_SEED).choice(n_all, min(N_PICK, n_all), replace=False))
    y = ds.labels[idx].astype(np.int64).ravel()
    bb = Backbone()
    F = []
    for s in range(0, len(idx), 2000):
        u8 = torch.from_numpy(MI.images(flag, "train", idx[s:s + 2000], ds)).to(DEV)
        with torch.no_grad():
            F.append(bb.cls_features(u8).double().cpu().numpy())
    F = feature_map(np.concatenate(F))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, F=F.astype(np.float32), y=y, idx=idx)
    return F, y


def stats(path, n_boot=5000):
    """D1: mean over the primary settings of rho = (worst_R1 - 0.5) / (worst_R0 - 0.5), bootstrap over seeds within
    settings; supported if the upper end of the 95 % interval is below 0.5. D2: mean of worst_R1 - worst_R1_nomask;
    supported if the upper end is at most 0.01."""
    res = json.load(open(path, encoding="utf-8"))
    runs = res["runs"]
    sett = {}
    for r in runs:
        sett.setdefault((r["dataset"], r["regime"]), []).append(r)
    prim = {k: v for k, v in sett.items() if k[1] in PRIMARY}
    rng = np.random.default_rng(0)

    def boot(fn):
        vals = np.array([np.mean([fn(r) for r in v]) for v in prim.values()])
        bs = []
        for _ in range(n_boot):
            bs.append(np.mean([np.mean([fn(v[i]) for i in rng.integers(0, len(v), len(v))]) for v in prim.values()]))
        return float(vals.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]

    rho = lambda r: (r["worst_R1"] - 0.5) / max(r["worst_R0"] - 0.5, 1e-3)  # noqa: E731
    d1, d1_ci = boot(rho)
    d2, d2_ci = boot(lambda r: r["worst_R1"] - r["worst_R1_nomask"])
    per = {}
    for (ds, rg), v in sorted(sett.items()):
        m = lambda k, v=v: float(np.mean([r[k] for r in v]))  # noqa: E731
        per[f"{ds}|{rg}"] = {"worst_R0": m("worst_R0"), "worst_R1": m("worst_R1"), "rho": float(np.mean([rho(r)
                             for r in v])), "trace_oracle": m("trace_oracle_w05"), "tpr1_R0": m("tpr1_worst_R0"),
                             "tpr1_R1": m("tpr1_worst_R1"), "runs_R1_p_below_005": int(sum(r["worst_R1_p"] < 0.05
                                                                                            for r in v)),
                             "runs": len(v), "top_R1": max(R1_MODEL_ATTACKS + R1_MASK_ATTACKS, key=lambda k: m(k))}
    out = {"D1_rho_mean": d1, "D1_ci95": d1_ci, "D1_supported": bool(d1_ci[1] < 0.5),
           "D2_mask_extra_mean": d2, "D2_ci95": d2_ci, "D2_supported": bool(d2_ci[1] <= 0.01),
           "primary_settings": len(prim), "per_setting": per}
    with open(os.path.splitext(path)[0] + "_stats.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_setting"}, indent=1))
    for k, v in per.items():
        print(f"{k:32s} R0 {v['worst_R0']:.3f}  R1 {v['worst_R1']:.3f} ({v['top_R1']})  rho {v['rho']:.2f}  "
              f"oracle {v['trace_oracle']:.3f}  TPR1% {v['tpr1_R0']:.3f}->{v['tpr1_R1']:.3f}  "
              f"p<0.05 {v['runs_R1_p_below_005']}/{v['runs']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(201, 211)))
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--out")
    ap.add_argument("--stats")
    a = ap.parse_args()
    if a.stats:
        stats(a.stats)
        return
    runs, skipped = [], []
    for flag in a.datasets:
        F, y = features(flag)
        K = int(y.max()) + 1
        for rg in a.regimes:
            nc, ni, nonid, newcls = REGIMES[rg]
            for seed in a.seeds:
                try:
                    r = run(F, y, K, nc, ni, nonid, newcls, seed, a.n_perm)
                except ValueError as e:
                    skipped.append({"dataset": flag, "regime": rg, "seed": seed, "why": str(e)})
                    print(f"{flag} {rg} seed {seed}: skipped ({e})", flush=True)
                    continue
                r.update(dataset=flag, regime=rg, seed=seed)
                runs.append(r)
                print(f"{flag} {rg} seed {seed}: R0 {r['worst_R0']:.3f}  R1 {r['worst_R1']:.3f} "
                      f"(no mask {r['worst_R1_nomask']:.3f}, p {r['worst_R1_p']:.3f})  oracle "
                      f"{r['trace_oracle_w05']:.3f}  masked-solve dev {r['masked_vs_lda_max_rel_dev']:.1e}", flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump({"runs": runs, "skipped": skipped}, fh, indent=1)
    stats(a.out)


if __name__ == "__main__":
    main()
