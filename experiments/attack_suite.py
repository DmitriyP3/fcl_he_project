#!/usr/bin/env python3
"""Attack suite (after review 12): every quantity a participant decrypts in the two-sided masked solve, attacked
with the attacks of the earlier scripts plus attacks found by a separate red-team pass.

Two-sided masked solve, per task t (experiments/masked_solve_twosided_check.py; cumulative sums G_t, C_t, N_t of
all clinics): the clinics decrypt
    N_t                 class counts
    QC_t = Q_t C_t      Q_t secret Haar (tau_t from its column norms; reveals C_t^T C_t)
    M_t = R_t A_t S_t   R_t, S_t secret Haar, A_t = a_t G_t + c_t I
    V_t = R_t C_t       the same R_t
    W1_t = S_t Z_t      Z_t = M_t^-1 V_t (known to every clinic)  -> W1_t = A_t^-1 C_t up to known factors
    W1_t^T C_t, W_t^T C_t   (K x K) -> the LDA model W_t, b_t
The attacker is the last clinic; members are the other clinics' last-task images, non-members class-matched images
that no clinic holds (the federations of decrypt_model_privacy.run, rebuilt by decrypt_model_mask.rebuild). Public
images: the pool images no clinic holds minus the non-member candidates; a third of them (calib) is held out as the
attacker's own non-members for choosing a variant, the rest (ref) with its own images is its reference data.

Families (score: larger = member):
  classifier   the attacks on the released classifiers of decrypt_model_privacy (pre-specified) and
               decrypt_model_lira (offline LiRA with 32 shadow models): the leakage of the model itself
  mask_old     the norm attacks of decrypt_model_mask on M_t (two-sided) and zspan
  mask_new     the attacks of this script on the extras (ATTACKS below)
worst_extra = max AUC over mask_old + mask_new; worst_classifier = max over classifier; the question is whether the
extras let the attacker beat the classifier leakage (worst_extra > worst_classifier) and whether they carry any
signal at all (permutation p of worst_extra, null of the maximum over the extra attacks).

    FCL_PROFILE=v2 python experiments/attack_suite.py --datasets pathmnist bloodmnist --seeds 1 2 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decrypt_model_lira as DL  # noqa: E402
import decrypt_model_mask as DM  # noqa: E402
import decrypt_model_privacy as D  # noqa: E402

from core.analytic import lda_weights  # noqa: E402
from core.masks import haar_orthogonal  # noqa: E402

MASK_SEED = 400_000          # the masks of this script: rng(MASK_SEED + 100 seed + 10 t + j), j = 0 Q, 1 R, 2 S


def release_twosided(F, fed, seed):
    """Per task the attacker's view (dict) and the truth used only for checks."""
    d = F.shape[1]
    view, truth = [], []
    for t in range(1, D.TASKS + 1):
        G, C, N = fed["cum"](range(fed["nc"]), t)
        K = C.shape[1]
        rng = [np.random.default_rng(MASK_SEED + 100 * seed + 10 * t + j) for j in range(3)]
        Q, R, S = (haar_orthogonal(d, r) for r in rng)
        ok = N > 0.5
        n_tot, k_ok = N[ok].sum(), ok.sum()
        QC = Q @ C
        tau = (np.trace(G) - (np.sum(QC[:, ok] ** 2, 0) / N[ok]).sum()) / max(1.0, n_tot - k_ok) / d
        a, c = (1.0 - D.SHRINK) / max(1.0, n_tot - k_ok), D.SHRINK * tau
        A = a * G + c * np.eye(d)
        mu = C / np.where(ok, N, 1.0)[None, :]
        mu[:, ~ok] = 0.0
        Mm, V = R @ A @ S, R @ C
        Z = np.linalg.solve(Mm, V)
        W1C = S @ Z                                   # = A^-1 C
        W1 = W1C / np.where(ok, N, 1.0)[None, :]
        W1[:, ~ok] = 0.0
        Kmat = mu.T @ W1
        W = W1 @ np.linalg.inv(np.eye(K) - a * np.diag(np.where(ok, N, 0.0)) @ Kmat)
        b = -0.5 * np.einsum("dk,dk->k", mu, W)
        b[~ok] = -np.inf
        W_ref, b_ref = lda_weights(G, C, N, shrink=D.SHRINK)
        assert np.abs(W - W_ref).max() <= 1e-6 * np.abs(W_ref).max(), "two-sided solve not the LDA"
        view.append(dict(N=N, QC=QC, M=Mm, V=V, Z=Z, W1=W1, W1C=W1C, W=W, b=b, tau=tau, a=a, c=c, n_tot=n_tot,
                         K1=W1C.T @ C, K2=W.T @ C))
        truth.append(dict(A=A, G=G, C=C, R=R, S=S, Q=Q))
    return view, truth


def context(F, y, K, regime, seed):
    fed = DM.rebuild(F, y, K, regime, seed)
    a_ = fed["a_"]
    own_idx = np.concatenate(fed["T"][a_])
    public = np.setdiff1d(fed["pool"], fed["non"])
    pr = np.random.default_rng(80_000 + seed).permutation(public)      # as decrypt_model_mask.run
    own_last = fed["T"][a_][-1]
    calib = pr[: min(len(own_last), len(pr) // 3)]
    ref = pr[len(calib):]
    view, truth = release_twosided(F, fed, seed)
    refi = np.concatenate([ref, own_idx])
    H = F[refi].T @ F[refi] / len(refi)
    own_sums = [fed["cum"]([a_], t) for t in range(1, D.TASKS + 1)]
    return dict(F=F, y=y, K=K, d=F.shape[1], fed=fed, view=view, truth=truth, own_idx=own_idx, own_last=own_last,
                own_task=[fed["T"][a_][t] for t in range(D.TASKS)], own_sums=own_sums, public=public, calib=calib,
                ref=ref, seed=seed, regime=regime, H=H)


# ---------------------------------------------------------------- attacks of the red-team pass
ATTACKS: dict = {}          # name -> (family, fn); family "classifier" (uses W, b, N only) or "extra"


def attack(name, family):
    def deco(fn):
        ATTACKS[name] = (family, fn)
        return fn
    return deco


def candidates_view(ctx, X, yX, family):
    """Run every attack of ATTACKS of one family on candidates X (rows) of classes yX: {name: scores}."""
    out = {}
    for nm, (fam, fn) in ATTACKS.items():
        if fam != family:
            continue
        r = fn(ctx, X, yX)
        if isinstance(r, dict):
            out.update({f"{nm}_{k}": v for k, v in r.items()})
        else:
            out[nm] = r
    return out


def _lda_inv(G, C, N, s=D.SHRINK):
    """mu (d x K), the inverse shrunk covariance, beta = (1 - s) / (n - K) and the mask of present classes: the
    parts of core.analytic.lda_weights."""
    d = G.shape[0]
    ok = N > 0.5
    mu = C / np.where(ok, N, 1.0)[None, :]
    mu[:, ~ok] = 0.0
    Sw = G - (mu * np.where(ok, N, 0.0)[None, :]) @ mu.T
    nn = max(1.0, N[ok].sum() - ok.sum())
    cov = (1.0 - s) * Sw / nn + s * np.trace(Sw / nn) / d * np.eye(d)
    return mu, np.linalg.inv(cov), (1.0 - s) / nn, ok


def _logits(Ci, mu, X, ok):
    W = Ci @ mu
    L = X @ W - 0.5 * np.einsum("dk,dk->k", mu, W)[None, :]
    L[:, ~ok] = -np.inf
    return L


def _feat(L, L2, yX):
    """log-softmax of the true class after task 3, its margin over the best other class, the log-softmax after
    task 2 (the IN and OUT shadows share it, the observation does not have to)."""
    def lsm(L_):
        Lf = np.where(np.isfinite(L_), L_, -1e9)
        m = Lf.max(1, keepdims=True)
        return (Lf - m - np.log(np.exp(Lf - m).sum(1, keepdims=True)))[np.arange(len(yX)), yX]
    Lf = np.where(np.isfinite(L), L, -1e9)
    tr = Lf[np.arange(len(yX)), yX]
    Lo = Lf.copy()
    Lo[np.arange(len(yX)), yX] = -np.inf
    return np.stack([np.maximum(lsm(L), -50.0), np.clip(tr - Lo.max(1), -50, 50), np.maximum(lsm(L2), -50.0)], 1)


def _in_logits(Ci, mu, beta, ok, N, X, k, z, s_tr=None):
    """Logits of every candidate x (rows of X, class k) under the LDA of the sums with one class-k image z swapped
    for x (G + x x^T - z z^T, C_k + x - z, counts unchanged): rank-3 Woodbury update of the inverse covariance in
    the basis (x, z, mu_k), and the change delta of the shrinkage target s tr(Sw) / d to first order
    ((S + delta I)^-1 ~ S^-1 - delta S^-2; s_tr = s / (d (n - K)))."""
    m = len(X)
    Nk = float(N[k])
    cx = X @ Ci                                        # rows: Ci x
    cz = Ci @ z
    a_xx = np.einsum("ij,ij->i", cx, X)
    a_xz = cx @ z
    a_xm = cx @ mu                                     # m x K
    a_zz = float(z @ cz)
    a_zm = cz @ mu                                     # K
    a_mm = mu.T @ Ci @ mu                              # K x K
    Cm = np.array([[1 - 1 / Nk, 1 / Nk, -1.0], [1 / Nk, -1 - 1 / Nk, 1.0], [-1.0, 1.0, 0.0]])
    UCU = np.empty((m, 3, 3))
    UCU[:, 0, 0], UCU[:, 0, 1], UCU[:, 0, 2] = a_xx, a_xz, a_xm[:, k]
    UCU[:, 1, 0], UCU[:, 1, 1], UCU[:, 1, 2] = a_xz, a_zz, a_zm[k]
    UCU[:, 2, 0], UCU[:, 2, 1], UCU[:, 2, 2] = a_xm[:, k], a_zm[k], a_mm[k, k]
    Bm = beta * Cm
    Mid = np.linalg.solve(np.eye(3)[None] + Bm[None] @ UCU, np.broadcast_to(Bm, (m, 3, 3)))
    u_x = np.stack([a_xx, a_xz, a_xm[:, k]], 1)                         # m x 3
    K = mu.shape[1]
    u_mu = np.stack([a_xm, np.broadcast_to(a_zm, (m, K)), np.broadcast_to(a_mm[k], (m, K))], 2)   # m x K x 3
    dlt = (u_x - np.stack([a_xz, np.full(m, a_zz), np.full(m, a_zm[k])], 1)) / Nk
    u_mu[:, k, :] += dlt
    s_pl = a_xm.copy()
    s_pl[:, k] += (a_xx - a_xz) / Nk
    q_pl = np.broadcast_to(np.diag(a_mm), (m, K)).copy()
    q_pl[:, k] += 2 * (a_xm[:, k] - a_zm[k]) / Nk + (a_xx - 2 * a_xz + a_zz) / Nk ** 2
    s = s_pl - np.einsum("mja,mab,mb->mj", u_mu, Mid, u_x)
    q = q_pl - np.einsum("mja,mab,mjb->mj", u_mu, Mid, u_mu)
    if s_tr is not None:
        # Sigma'^-1 x and Sigma'^-1 mu'_j as vectors (basis Ci x, Ci z, Ci mu_k), then the first-order trace term
        cmk = Ci @ mu[:, k]
        CiM = Ci @ mu                                                  # d x K
        basis = np.stack([cx, np.broadcast_to(cz, cx.shape), np.broadcast_to(cmk, cx.shape)], 1)   # m x 3 x d
        vx = cx - np.einsum("mab,mb,mad->md", Mid, u_x, basis)
        vmu = np.broadcast_to(CiM.T, (m, K, CiM.shape[0])).copy()
        vmu[:, k, :] += (cx - cz[None]) / Nk
        vmu -= np.einsum("mja,mab,mbd->mjd", u_mu, Mid, basis)
        dmu = (X - z[None]) / Nk
        dtr = (np.einsum("ij,ij->i", X, X) - z @ z - Nk * (2 * dmu @ mu[:, k] + np.einsum("ij,ij->i", dmu, dmu)))
        delta = s_tr * dtr                                             # m
        s = s - delta[:, None] * np.einsum("mjd,md->mj", vmu, vx)
        q = q - delta[:, None] * np.einsum("mjd,mjd->mj", vmu, vmu)
    L = s - 0.5 * q
    L[:, ~ok] = -np.inf
    return L


N_SHADOW_ONLINE = 128


@attack("lira_online", "classifier")
def lira_online(ctx, X, yX):
    """Online LiRA (Carlini et al., 2022) with exact IN/OUT shadows: shadow federations of the attacker's own sums
    plus public images drawn with the released per-task counts of the others; IN = one class-k public image of the
    last task swapped for the candidate. Features: _feat; per candidate Gaussian IN and OUT means with a pooled
    covariance; score = Gaussian log-likelihood ratio of the observed features."""
    F, y, view, K = ctx["F"], ctx["y"], ctx["view"], ctx["K"]
    W3, b3, W2, b2 = view[-1]["W"], view[-1]["b"], view[-2]["W"], view[-2]["b"]
    obs = _feat(X @ W3 + b3, X @ W2 + b2, yX)
    Ncum = [np.zeros(K)] + [v["N"] for v in view]
    own_cnt = [np.bincount(y[ix], minlength=K) for ix in ctx["own_task"]]
    others = [np.maximum(Ncum[t + 1] - Ncum[t] - own_cnt[t], 0).astype(int) for t in range(D.TASKS)]
    ref = ctx["ref"]
    byk = [ref[y[ref] == k] for k in range(K)]
    rng = np.random.default_rng(70_000 + ctx["seed"])
    fin, fout = [], []
    for _ in range(N_SHADOW_ONLINE):
        perm = [rng.permutation(b) for b in byk]
        used = np.zeros(K, int)
        draw = []
        for t in range(D.TASKS):
            ix = []
            for k in range(K):
                c = int(min(others[t][k], len(perm[k]) - used[k]))
                ix.append(perm[k][used[k]: used[k] + c])
                used[k] += c
            draw.append(np.concatenate(ix).astype(int))
        sums = []
        acc = [np.zeros((ctx["d"], ctx["d"])), np.zeros((ctx["d"], K)), np.zeros(K)]
        for t in range(D.TASKS):
            g, c, n = D.sums(F[draw[t]], y[draw[t]], K)
            acc = [acc[0] + g, acc[1] + c, acc[2] + n]
            o = ctx["own_sums"][t]
            sums.append((acc[0] + o[0], acc[1] + o[1], acc[2] + o[2]))
        mu2, Ci2, _, ok2 = _lda_inv(*sums[1])
        L2 = _logits(Ci2, mu2, X, ok2)
        mu3, Ci3, beta3, ok3 = _lda_inv(*sums[2])
        L3o = _logits(Ci3, mu3, X, ok3)
        L3i = L3o.copy()
        last = draw[2]
        for k in np.unique(yX):
            rows = yX == k
            zk = last[y[last] == k]
            if len(zk) == 0:
                continue
            z = F[rng.choice(zk)]
            nn3 = max(1.0, sums[2][2][ok3].sum() - ok3.sum())
            L3i[rows] = _in_logits(Ci3, mu3, beta3, ok3, sums[2][2], X[rows], k, z, D.SHRINK / (ctx["d"] * nn3))
        fin.append(_feat(L3i, L2, yX))
        fout.append(_feat(L3o, L2, yX))
    fin, fout = np.array(fin), np.array(fout)                        # S x m x 3
    m_in, m_out = fin.mean(0), fout.mean(0)
    res = np.concatenate([fin - m_in[None], fout - m_out[None]], 0)  # 2S x m x 3
    cov = np.einsum("smi,smj->mij", res, res) / (res.shape[0] - 2) + 1e-6 * np.eye(3)[None]
    dlt = m_in - m_out
    w = np.linalg.solve(cov, dlt[..., None])[..., 0]
    return np.einsum("mi,mi->m", w, obs - 0.5 * (m_in + m_out))


def _class_mean_estimates(ctx, t):
    """The class sums C_t as the attacker reconstructs them: the part in span(W1_t) exactly (W1C^T C = C^T A^-1 C
    is released), the rest from the public model B_t = a n H + c I of A_t (C ~ B W1C), rescaled per class to the
    exact norm |C_k| (C^T C = V^T V)."""
    v = ctx["view"][t]
    W1C, C1 = v["W1C"], v["K1"]
    ok = v["N"] > 0.5
    Cc = np.zeros_like(W1C)
    Wk = W1C[:, ok]
    P_in = Wk @ np.linalg.solve(Wk.T @ Wk, C1[np.ix_(ok, ok)])            # P C exactly
    Proj = Wk @ np.linalg.solve(Wk.T @ Wk, Wk.T)
    B = v["a"] * v["n_tot"] * ctx["H"] + v["c"] * np.eye(ctx["d"])
    res = (np.eye(ctx["d"]) - Proj) @ (B @ Wk)
    nrm2 = np.diag(v["V"].T @ v["V"])[ok]
    want = np.sqrt(np.maximum(nrm2 - np.sum(P_in ** 2, 0), 0.0))
    res = res * (want / (np.linalg.norm(res, axis=0) + 1e-30))[None]
    Cc[:, ok] = P_in + res
    return Cc


def _public_cov(ctx):
    """Public class means (d x K), the pooled public within-class covariance shrunk by 0.1, public counts."""
    F, y, K, ref = ctx["F"], ctx["y"], ctx["K"], ctx["ref"]
    Pm = np.stack([F[ref][y[ref] == k].mean(0) if np.any(y[ref] == k) else np.zeros(ctx["d"]) for k in range(K)], 1)
    Rr = F[ref] - Pm[:, y[ref]].T
    Sp = Rr.T @ Rr / max(1, len(ref) - K)
    Sp = 0.9 * Sp + 0.1 * np.trace(Sp) / ctx["d"] * np.eye(ctx["d"])
    return Pm, Sp, np.bincount(y[ref], minlength=K).astype(float)


def _tracing_variants(ctx, X, yX, C3, C2):
    import means_privacy as MP
    N3, N2 = ctx["view"][2]["N"], ctx["view"][1]["N"]
    o3, o2 = ctx["own_sums"][2], ctx["own_sums"][1]
    CL = (C3 - C2) - (o3[1] - o2[1])
    NL = (N3 - N2) - (o3[2] - o2[2])
    CR, NR = C2 - o2[1], N2 - o2[2]
    muL, mR = CL / np.maximum(NL, 1)[None], CR / np.maximum(NR, 1)[None]
    Pm, Sp, n_pub = _public_cov(ctx)
    return {"pub": MP.tracing_scores(X, yX, muL, np.maximum(NL, 1), mR, np.maximum(NR, 1), Sp),
            "plain": MP.tracing_scores(X, yX, muL, np.maximum(NL, 1), mR, np.maximum(NR, 1), None),
            "pubref": MP.tracing_scores(X, yX, muL, np.maximum(NL, 1), Pm, np.maximum(n_pub, 1), Sp)}


@attack("mfc", "classifier")
def matched_filter_classifier(ctx, X, yX):
    """The classifier-only twin of mf: class sums N_t Sigma_pub W_t, Sigma_pub the LDA covariance model of the
    public images (pooled within-class covariance, shrinkage as the protocol), with the same tracing variants; the
    difference mf - mfc is what the extra decryptions add to this attack."""
    _, Sp0, _ = _public_cov(ctx)
    Cs = []
    for t in (2, 1):
        v = ctx["view"][t]
        Cs.append(Sp0 @ v["W"] * v["N"][None])
    return _tracing_variants(ctx, X, yX, Cs[0], Cs[1])


@attack("mf", "extra")
def matched_filter(ctx, X, yX):
    """Tracing on the others' last-task class means reconstructed by _class_mean_estimates (uses the released
    C^T A^-1 C and |C_k|), whitened by the public within-class covariance (pub), not whitened (plain), and against
    the public class means as reference (pubref)."""
    C3, C2 = _class_mean_estimates(ctx, 2), _class_mean_estimates(ctx, 1)
    return _tracing_variants(ctx, X, yX, C3, C2)


@attack("rlev", "extra")
def restricted_leverage(ctx, X, yX):
    """Quadratic forms of A_t restricted to span(W1_t): with Gm = E^T V (E the eigenvectors of M M^T, so
    Gm = D U^T C, D unknown signs) and the eigenvalues lam of A_t, (W1C a)^T f(A) (W1C a) = a^T Gm^T f(lam) /
    lam^2 Gm a for a = argmin |W1C a - x|; normalised by the same form of the public model B_t; members lower the
    inverse forms. f in {A^-1, A^-2, (A + c I)^-1}; task 3 and task 3 minus task 2."""
    out = {}
    vals = {}
    for t in (1, 2):
        v = ctx["view"][t]
        ok = v["N"] > 0.5
        ev, E = np.linalg.eigh(v["M"] @ v["M"].T)
        lam = np.sqrt(np.maximum(ev, 1e-300))
        Gm = E.T @ v["V"][:, ok]
        Wk = v["W1C"][:, ok]
        al = np.linalg.lstsq(Wk, X.T, rcond=None)[0]                     # K' x m
        Px = (Wk @ al).T                                                  # m x d
        B = v["a"] * v["n_tot"] * ctx["H"] + v["c"] * np.eye(ctx["d"])
        eb, Ub = np.linalg.eigh(B)
        pb = Px @ Ub
        for nm, f in (("inv", lambda l_: 1.0 / l_), ("inv2", lambda l_: 1.0 / l_ ** 2),
                      ("invc", lambda l_, c=v["c"]: 1.0 / (l_ + c))):
            Q = Gm.T @ (Gm * (f(lam) / lam ** 2)[:, None])
            e = np.einsum("km,kl,lm->m", al, Q, al)
            e_b = (pb ** 2) @ f(eb)
            vals[(nm, t)] = -np.log(np.maximum(e, 1e-300) / np.maximum(e_b, 1e-300))
    for nm in ("inv", "inv2", "invc"):
        out[nm] = vals[(nm, 2)]
        out[f"{nm}_diff"] = vals[(nm, 2)] - vals[(nm, 1)]
    return out


def mask_old_scores(ctx, X):
    """decrypt_model_mask.norm_scores (two-sided) and zspan_ratio on candidates X."""
    F, view, d = ctx["F"], ctx["view"], ctx["d"]
    refi = np.concatenate([ctx["ref"], ctx["own_idx"]])
    H = F[refi].T @ F[refi] / len(refi)
    Ms = [v["M"] for v in view]
    ac = [(v["a"], v["c"]) for v in view]
    ntot = [v["n_tot"] for v in view]
    sc = DM.norm_scores(X, Ms, ac, H, ntot, d, True)
    Z, W1 = view[-1]["Z"], view[-1]["W1C"]
    Zp, W1p = view[-2]["Z"], view[-2]["W1C"]
    al = np.linalg.lstsq(W1, X.T, rcond=None)[0]
    alp = np.linalg.lstsq(W1p, X.T, rcond=None)[0]
    n3 = np.sum((Ms[-1] @ (Z @ al)) ** 2, 0)
    n2 = np.sum((Ms[-2] @ (Zp @ alp)) ** 2, 0)
    sc["zspan_ratio"] = n3 / (n2 + 1e-30)
    return sc


def run(F, y, K, regime, seed, n_perm=200, classifier=True):
    from prompt_privacy import tpr_at
    t0 = time.perf_counter()
    ctx = context(F, y, K, regime, seed)
    fed = ctx["fed"]
    Fc, yc, lab = fed["Fc"], fed["yc"], fed["lab"]
    out = {"members": int(lab.sum())}
    sc_old = mask_old_scores(ctx, Fc)
    sc_new = candidates_view(ctx, Fc, yc, "extra")
    cnew = candidates_view(ctx, Fc, yc, "classifier")
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)  # noqa: E731
    # the strongest classifier attack combined with each extra-based tracing variant (an attacker uses both)
    for k in [k for k in sc_new if k.startswith("mf_")]:
        sc_new[f"combo_lira_{k}"] = z(cnew["lira_online"]) + z(sc_new[k])
    for k in [k for k in cnew if k.startswith("mfc_")]:          # its classifier-only twin
        cnew[f"combo_lira_{k}"] = z(cnew["lira_online"]) + z(cnew[k])
    extra = {**{f"old:{k}": v for k, v in sc_old.items()}, **{f"new:{k}": v for k, v in sc_new.items()}}
    aucs = {k: D.auc(v, lab) for k, v in extra.items()}
    out.update({f"auc|{k}": v for k, v in aucs.items()})
    out["worst_extra"] = max(aucs.values())
    out["top_extra"] = max(aucs, key=aucs.get)
    out["worst_new"] = max([v for k, v in aucs.items() if k.startswith("new:")], default=0.5)
    out["worst_old"] = max(v for k, v in aucs.items() if k.startswith("old:"))
    out["tpr1_worst_extra"] = float(max(tpr_at(v, lab) for v in extra.values()))
    prng = np.random.default_rng(60_000 + seed)
    names = list(extra)
    null = [max(D.auc(extra[k], p_) for k in names) for p_ in (prng.permutation(lab) for _ in range(n_perm))]
    out["worst_extra_p"] = float((1 + np.sum(np.array(null) >= out["worst_extra"] - 1e-12)) / (n_perm + 1))
    old_names = [k for k in names if k.startswith("old:")]
    prng = np.random.default_rng(61_000 + seed)
    null = [max(D.auc(extra[k], p_) for k in old_names) for p_ in (prng.permutation(lab) for _ in range(n_perm))]
    out["worst_old_p"] = float((1 + np.sum(np.array(null) >= out["worst_old"] - 1e-12)) / (n_perm + 1))
    mf = [v for k, v in aucs.items() if k.startswith("new:mf_")]
    old_names = [k for k in names if k.startswith("old:") or k.startswith("new:mf_") or k.startswith("new:rlev")]
    prng = np.random.default_rng(62_000 + seed)
    noncombo = max(aucs[k] for k in old_names)
    null = [max(D.auc(extra[k], p_) for k in old_names) for p_ in (prng.permutation(lab) for _ in range(n_perm))]
    out["worst_extra_nocombo"] = noncombo
    out["worst_extra_nocombo_p"] = float((1 + np.sum(np.array(null) >= noncombo - 1e-12)) / (n_perm + 1))
    if classifier:
        nc, ni, nonid, newcls = D.REGIMES[regime]
        o, sc, lab0 = DL.original_scores(F, y, K, nc, ni, nonid, newcls, seed)
        new, lab2, _ = DL.shadow_scores(F, y, K, nc, ni, nonid, newcls, seed)
        assert np.array_equal(lab0, lab) and np.array_equal(lab2, lab), "candidates differ"
        cls = {**{k: sc[k] for k in D.R1_MODEL_ATTACKS}, **new}
        ca = {k: D.auc(v, lab) for k, v in cls.items()}
        out["worst_classifier_before"] = max(ca.values())
        ca.update({f"new:{k}": D.auc(v, lab) for k, v in cnew.items()})
        out.update({f"auc|cls:{k}": v for k, v in ca.items()})
        out["tpr1_worst_classifier"] = float(max(tpr_at(v, lab) for v in list(cls.values()) + list(cnew.values())))
        out["worst_classifier"] = max(ca.values())
        out["top_classifier"] = max(ca, key=ca.get)
        out["worst_R0"] = o["worst_R0"]
        out["worst_all"] = max(out["worst_classifier"], out["worst_extra"])
        out["mf_minus_mfc"] = max(mf) - max(v for k, v in ca.items() if k.startswith("new:mfc_"))
        out["worst_R0_all"] = max(out["worst_R0"], out["worst_all"])
    out["seconds"] = time.perf_counter() - t0
    return out


PRIMARY = DM.PRIMARY


def stats(paths, n_boot=5000):
    """Summary fixed in the attack-suite protocol (bootstrap over seeds within dataset x regime settings, mean over
    the primary settings):
      AS1  delta = worst_all - worst_classifier (what every extra decryption adds to the strongest attack on the
           released classifiers); 'the extras add nothing found' if the upper end of the 95 % interval <= 0.01
      AS2  share of primary runs where the old mask attacks have permutation p < 0.05 (replication of TS1, <= 0.10)
      AS3  rho_all = (worst_all - 1/2) / (worst_R0_all - 1/2); wording: upper end < 0.5 'more than halves', interval
           containing 0.5 'about halves', lower end > 0.5 'reduces by less than half'
    plus descriptive: worst_classifier before and after the new classifier attacks, mf - mfc, runs where an extra
    attack is the strongest."""
    runs = []
    for p_ in paths:
        runs += json.load(open(p_, encoding="utf-8"))["runs"]
    sett = {}
    for r in runs:
        sett.setdefault((r["dataset"], r["regime"]), []).append(r)
    prim = {k: v for k, v in sett.items() if k[1] in PRIMARY}
    rng = np.random.default_rng(0)

    def boot(fn, which):
        vals = np.array([np.mean([fn(r) for r in v]) for v in which.values()])
        bs = [np.mean([np.mean([fn(v[i]) for i in rng.integers(0, len(v), len(v))]) for v in which.values()])
              for _ in range(n_boot)]
        return float(vals.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]

    out = {"runs": len(runs), "primary_runs": int(sum(len(v) for v in prim.values())), "primary_settings": len(prim)}
    out["AS1_delta"], out["AS1_ci95"] = boot(lambda r: r["worst_all"] - r["worst_classifier"], prim)
    out["AS1_supported"] = bool(out["AS1_ci95"][1] <= 0.01)
    pr = [r for v in prim.values() for r in v]
    out["AS2_old_p_below_005"] = int(sum(r["worst_old_p"] < 0.05 for r in pr))
    out["AS2_share"] = out["AS2_old_p_below_005"] / max(1, len(pr))
    out["AS2_supported"] = bool(out["AS2_share"] <= 0.10)
    rho = lambda r: (r["worst_all"] - 0.5) / max(r["worst_R0_all"] - 0.5, 1e-3)  # noqa: E731
    out["AS3_rho"], out["AS3_ci95"] = boot(rho, prim)
    lo, hi = out["AS3_ci95"]
    out["AS3_wording"] = ("more than halves" if hi < 0.5 else "reduces by less than half" if lo > 0.5
                          else "about halves")
    out["worst_classifier_before_mean"], _ = boot(lambda r: r["worst_classifier_before"], prim)
    out["worst_classifier_mean"], _ = boot(lambda r: r["worst_classifier"], prim)
    out["worst_all_mean"], _ = boot(lambda r: r["worst_all"], prim)
    out["worst_R0_all_mean"], _ = boot(lambda r: r["worst_R0_all"], prim)
    out["mf_minus_mfc"], out["mf_minus_mfc_ci95"] = boot(lambda r: r["mf_minus_mfc"], prim)
    out["extra_strongest_runs"] = int(sum(r["worst_extra"] > r["worst_classifier"] for r in pr))
    out["new_classifier_attack_strongest_runs"] = int(sum(r["worst_classifier"] > r["worst_classifier_before"] + 1e-12
                                                          for r in pr))
    out["max_run_worst_all"] = float(max(r["worst_all"] for r in runs))
    per = {}
    for rg in sorted({r["regime"] for r in runs}):
        v = [r for r in runs if r["regime"] == rg]
        m = lambda k, v=v: float(np.mean([r[k] for r in v]))  # noqa: E731
        per[rg] = {"runs": len(v), "classifier_before": m("worst_classifier_before"),
                   "classifier": m("worst_classifier"), "all": m("worst_all"), "R0_all": m("worst_R0_all"),
                   "delta": m("worst_all") - m("worst_classifier"), "mf_minus_mfc": m("mf_minus_mfc"),
                   "old_p_below_005": int(sum(r["worst_old_p"] < 0.05 for r in v)),
                   "extra_p_below_005": int(sum(r["worst_extra_p"] < 0.05 for r in v)),
                   "tpr1_classifier": m("tpr1_worst_classifier"), "tpr1_extra": m("tpr1_worst_extra"),
                   "top_extra": {k: int(sum(r["top_extra"] == k for r in v)) for k in sorted({r["top_extra"]
                                                                                             for r in v})},
                   "top_classifier": {k: int(sum(r["top_classifier"] == k for r in v))
                                      for k in sorted({r["top_classifier"] for r in v})}}
    out["per_regime"] = per
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["pathmnist", "bloodmnist"])
    ap.add_argument("--regimes", nargs="+", default=list(DM.PRIMARY))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--no-classifier", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--stats", nargs="+", help="summarise these result files and exit")
    ap.add_argument("--stats-out")
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        if a.stats_out:
            with open(a.stats_out, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "per_regime"}, indent=1))
        for k, v in res["per_regime"].items():
            print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})
        return
    if not a.out:
        ap.error("--out is required")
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
                    r = run(F, y, K, rg, seed, a.n_perm, not a.no_classifier)
                except ValueError as e:
                    skipped.append({"dataset": flag, "regime": rg, "seed": seed, "why": str(e)})
                    continue
                r.update(dataset=flag, regime=rg, seed=seed)
                runs.append(r)
                print(f"{flag} {rg} {seed}: extra {r['worst_extra']:.3f} ({r['top_extra']}, p "
                      f"{r['worst_extra_p']:.3f}) new {r['worst_new']:.3f} old {r['worst_old']:.3f} classifier "
                      f"{r.get('worst_classifier', float('nan')):.3f} ({r.get('top_classifier', '')}) "
                      f"[{r['seconds']:.0f} s]", flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump({"runs": runs, "skipped": skipped}, fh, indent=1)


if __name__ == "__main__":
    main()
