"""The shared-means exchange under DP, and a tracing attack on class sums (after review 9).

Exchange. Every clinic releases, once per task, its class sums C_t (d x K) and counts n_t (K) with Gaussian noise
distributed between the clinics (each clinic adds N(0, (z sqrt 2)^2 / (N - 1)) per entry, so the others' sum has
noise z sqrt 2 per entry; z for (eps, delta) of one Gaussian release; one image enters one release of sensitivity
sqrt 2 for a unit feature, so the whole stream is (eps, delta)-DP). A clinic keeps its own exact sums. Its LDA uses
its own within-class covariance (shrinkage 0.1) and the class means
    mu_k(beta) = (C_own,k + beta C_others,k) / (n_own,k + beta n_others,k),
where the others' part of class k is used only if their noisy count exceeds three standard deviations of its noise
(otherwise beta = 0 for that class); beta in (0, 0.25, 0.5, 0.75, 1) is chosen on the clinic's own validation images
(ties: the larger beta). beta = 0 is working alone; post-processing, no further privacy cost.

Attack (tracing, Homer et al. 2008; Dwork et al. 2015). A participating clinic decrypts the others' sums of every
task. For a candidate x of class y, members being the others' last task:
    z = (x - m_ref)^T S^-1 (mu_last - m_ref) / (|S^-1/2 (x - m_ref)| sqrt(1/n_last + 1/n_ref)),
m_ref the others' class mean from the earlier tasks, mu_last their last-task class mean, S the attacker's own pooled
within-class covariance with shrinkage 0.5 (primary; 0.1 and no whitening are also reported).
"""
from __future__ import annotations

import numpy as np

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def within_cov(G, C, N, shrink):
    """Pooled within-class covariance from the sums of one clinic, shrunk towards (tr/d) I."""
    d = G.shape[0]
    ok = N > 0.5
    mu = C / np.where(ok, N, 1.0)[None, :]
    mu[:, ~ok] = 0.0
    Sw = G - (mu * np.where(ok, N, 0.0)[None, :]) @ mu.T
    Sw = Sw / max(1.0, N[ok].sum() - ok.sum())
    return (1.0 - shrink) * Sw + (shrink * np.trace(Sw) / d) * np.eye(d)


def lda_from(cov, C_mean, N_mean):
    """LDA weights and biases from a covariance and class sums/counts that give the means (equal priors)."""
    ok = N_mean > 0.5
    mu = C_mean / np.where(ok, N_mean, 1.0)[None, :]
    mu[:, ~ok] = 0.0
    W = np.linalg.solve(cov, mu)
    b = -0.5 * np.einsum("dk,dk->k", mu, W)
    b[~ok] = -np.inf
    return W, b


def shared_means_lda(G_o, C_o, N_o, C_x, N_x, beta, n_min=0.0, shrink=0.1):
    """LDA with the clinic's own covariance and the means of its own sums plus beta times the others' sums; the
    others' part of a class is used only if their count exceeds n_min."""
    use = (N_x > n_min).astype(float) * beta
    C_m = C_o + C_x * use[None, :]
    N_m = N_o + np.maximum(N_x, 0.0) * use
    return lda_from(within_cov(G_o, C_o, N_o, shrink), C_m, N_m)


def subspace_means_lda(G_o, C_o, N_o, P_x, N_x, V, beta, n_min=0.0, shrink=0.1):
    """As shared_means_lda, but the others release only their class sums projected on the columns of V (d x k,
    orthonormal; P_x = V^T C_x): inside span(V) the class mean pools own and beta times the others' images, outside
    it the clinic's own mean is kept."""
    use = (N_x > n_min).astype(float) * beta
    ok = N_o > 0.5
    mu_o = C_o / np.where(ok, N_o, 1.0)[None, :]
    mu_o[:, ~ok] = 0.0
    N_m = N_o + np.maximum(N_x, 0.0) * use
    has = N_m > 0.5
    sub = (V.T @ C_o + P_x * use[None, :]) / np.where(has, N_m, 1.0)[None, :]
    mu = V @ sub + (mu_o - V @ (V.T @ mu_o))
    # a class that the clinic has never seen: its mean lies in span(V) only
    return lda_from(within_cov(G_o, C_o, N_o, shrink), mu * np.where(has, 1.0, 0.0)[None, :], has.astype(float))


def iv_means_lda(G_o, C_o, N_o, C_x, N_x, sd_x, n_min=0.0, shrink=0.1):
    """Class means that weigh the clinic's own mean and the others' noisy mean by their inverse variances, per
    class: var_own = v / n_own and var_others = v / n_x + sd_x^2 / n_x^2 per entry, with v the clinic's own
    within-class variance per entry and sd_x the known noise sd of one entry of the others' summed release.
    Without noise this is the pooled mean (beta = 1); no validation images and no privacy cost (post-processing)."""
    cov = within_cov(G_o, C_o, N_o, shrink)
    d = cov.shape[0]
    v = max(np.trace(cov) / d, 1e-12)
    own, oth = N_o > 0.5, N_x > max(n_min, 0.5)
    mu_o = C_o / np.where(own, N_o, 1.0)[None, :]
    mu_x = C_x / np.where(oth, N_x, 1.0)[None, :]
    p_o = np.where(own, N_o / v, 0.0)
    nx = np.where(oth, N_x, 1.0)
    p_x = np.where(oth, 1.0 / (v / nx + sd_x ** 2 / nx ** 2), 0.0)
    has = own | oth
    w = np.where(has, p_x / np.where(has, p_o + p_x, 1.0), 0.0)
    mu = mu_o * (1.0 - w)[None, :] + mu_x * w[None, :]
    return lda_from(cov, mu * has[None, :], has.astype(float))


def means_lda(G_o, C_o, N_o, C_x, N_x, beta, n_min=0.0, V=None):
    """shared_means_lda, or subspace_means_lda when the others' release is projected on V."""
    if V is None:
        return shared_means_lda(G_o, C_o, N_o, C_x, N_x, beta, n_min)
    return subspace_means_lda(G_o, C_o, N_o, C_x, N_x, V, beta, n_min)


def choose_beta(G_o, C_o, N_o, C_x, N_x, Fv, yv, n_min=0.0, betas=BETAS, V=None):
    """beta with the best accuracy on the clinic's validation images (ties: the larger beta); with V, C_x is the
    others' projected release (subspace_means_lda)."""
    best = None
    for beta in sorted(betas, reverse=True):
        W, b = means_lda(G_o, C_o, N_o, C_x, N_x, beta, n_min, V)
        acc = float(((Fv @ W + b).argmax(1) == yv).mean()) if len(yv) else 0.0
        if best is None or acc > best[0] + 1e-12:
            best = (acc, beta)
    return best[1]


def tracing_scores(Fc, yc, mu_last, n_last, m_ref, n_ref, S=None):
    """z score of every candidate (rows of Fc, classes yc) against the others' last-task class means mu_last
    (d x K, counts n_last) and their earlier-task class means m_ref (counts n_ref); S: whitening covariance
    (None: no whitening)."""
    a = Fc - m_ref[:, yc].T
    bv = (mu_last - m_ref)[:, yc].T
    P = np.eye(Fc.shape[1]) if S is None else np.linalg.inv(S)
    T = np.einsum("ij,jk,ik->i", a, P, bv)
    na = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", a, P, a), 1e-24))
    se = np.sqrt(1.0 / np.maximum(n_last[yc], 1.0) + 1.0 / np.maximum(n_ref[yc], 1.0))
    return T / (na * se)


def matched_candidates(mem_idx, y_mem, pool_idx, y_pool, rng):
    """Members and non-members of equal class counts: per class, as many as both sides have (members subsampled,
    non-members drawn from pool_idx, images of the same split that no clinic holds)."""
    ms, ns = [], []
    for k in np.unique(y_mem):
        m_k, p_k = mem_idx[y_mem == k], pool_idx[y_pool == k]
        c = min(len(m_k), len(p_k))
        if c:
            ms.append(rng.choice(m_k, c, replace=False))
            ns.append(rng.choice(p_k, c, replace=False))
    return (np.concatenate(ms), np.concatenate(ns)) if ms else (np.zeros(0, int), np.zeros(0, int))


def top_subspace(G, k):
    """Orthonormal d x k basis of the top-k eigenvectors of a (noisy, symmetrised) second-moment matrix."""
    ev, U = np.linalg.eigh(0.5 * (G + G.T))
    return U[:, np.argsort(ev)[::-1][:k]]


def noisy_sym(G, sd, rng):
    """G plus symmetric Gaussian noise: the upper triangle with the diagonal drawn once (sensitivity 1 for unit f)."""
    if sd <= 0:
        return G
    E = np.triu(rng.normal(0.0, sd, G.shape))
    return G + E + np.triu(E, 1).T


def noisy(v, sd, rng):
    return v + rng.normal(0.0, sd, v.shape) if sd > 0 else v


def projection(d, k, seed=20261202):
    """A fixed random orthonormal projection d -> k, known to every party (public seed)."""
    A = np.random.default_rng(seed).normal(size=(d, k))
    Q, _ = np.linalg.qr(A)
    return Q[:, :k]


def project(F, R):
    """Features projected by R and normalised to unit length again (the sensitivity stays sqrt 2)."""
    P = F @ R
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
