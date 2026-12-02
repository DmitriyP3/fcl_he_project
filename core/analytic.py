"""Analytic (gradient-free) federated continual learning on encrypted statistics (method 2).

The classifier on top of the frozen backbone is ridge regression on one-hot
labels. It depends on the data only through two sums,

    G = sum_i f_i f_i^T      (d x d)
    C = sum_i f_i y_i^T      (d x K)
    W = (G + lam I)^{-1} C,

which are additive over images, clinics and tasks. For every task a clinic
encrypts (G_t, C_t) of its new data once, the server adds the ciphertexts,
and the clinics decrypt the sum and solve the system locally. The result
equals joint training on the union of all clinics and tasks and does not
depend on the task order. Differential privacy is a single Gaussian release of
the statistics (sufficient-statistics perturbation).

With classifier="lda" the same sums plus the class counts give linear
discriminant analysis with a shrunk pooled covariance and equal class priors,

    mu_c = C[:, c] / n_c,   S_w = G - sum_c n_c mu_c mu_c^T,

which is less sensitive to class imbalance than regression on one-hot labels.

The analytic classifier itself follows AFL / AFCL (Zhuang et al.; Tang et al.).
"""
from __future__ import annotations

import math
import os

import numpy as np

from .crypto import Aggregator
from .dp_accountant import epsilon, noise_for_epsilon
from .metrics import summarize

SQRT2 = math.sqrt(2.0)


def feature_map(X: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation, ||f|| = 1 (bounds the DP sensitivity)."""
    X = np.asarray(X, dtype=np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def client_stats(F: np.ndarray, y: np.ndarray, K: int):
    Y = np.zeros((len(y), K), dtype=np.float64)
    if len(y):
        Y[np.arange(len(y)), y] = 1.0
    return F.T @ F, F.T @ Y


def pack(G: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Upper triangle of G and all of C as one vector.

    Off-diagonal entries are scaled by sqrt(2), so the vector norm equals
    sqrt(||G||_F^2 + ||C||_F^2); for one image with ||f|| = 1 it is sqrt(2).
    """
    d = G.shape[0]
    iu = np.triu_indices(d)
    w = np.where(iu[0] == iu[1], 1.0, SQRT2)
    return np.concatenate([G[iu] * w, C.reshape(-1)])


def unpack(vec: np.ndarray, d: int, K: int):
    iu = np.triu_indices(d)
    n_g = len(iu[0])
    w = np.where(iu[0] == iu[1], 1.0, SQRT2)
    G = np.zeros((d, d), dtype=np.float64)
    G[iu] = vec[:n_g] / w
    G = G + np.triu(G, 1).T
    C = np.asarray(vec[n_g:n_g + d * K], dtype=np.float64).reshape(d, K)
    return G, C


def packed_size(d: int, K: int) -> int:
    return d * (d + 1) // 2 + d * K


SENSITIVITY = SQRT2      # L2 sensitivity of pack(...) to a single image
SENSITIVITY_LDA = math.sqrt(3.0)   # pack(...) plus one class count


def solve(G: np.ndarray, C: np.ndarray, lam: float) -> np.ndarray:
    d = G.shape[0]
    return np.linalg.solve(G + lam * np.eye(d), C)


def lda_weights(G: np.ndarray, C: np.ndarray, counts: np.ndarray,
                shrink: float = 0.1, ridge: float = 0.0):
    """LDA from the sums: returns (W [d, k], bias [k]) for equal class priors.

    Classes without images get a bias of -inf and are never predicted. ridge is
    added to the covariance diagonal (used when DP noise makes it indefinite).
    """
    d = G.shape[0]
    counts = np.asarray(counts, dtype=np.float64)
    ok = counts > 0.5
    n = np.where(ok, counts, 1.0)
    mu = C / n[None, :]
    mu[:, ~ok] = 0.0
    Sw = G - (mu * np.where(ok, counts, 0.0)[None, :]) @ mu.T
    cov = Sw / max(1.0, counts[ok].sum() - ok.sum())
    cov = (1.0 - shrink) * cov + (shrink * np.trace(cov) / d + ridge) * np.eye(d)
    W = np.linalg.solve(cov, mu)
    bias = -0.5 * np.einsum("dk,dk->k", mu, W)
    bias[~ok] = -np.inf
    return W, bias


def run_analytic_fcl(cfg, clients_data, mode: str = "fed", lam: float = 1e-2,
                     label_space: str = "disjoint",
                     dp_eps: float | None = None, dp_delta: float = 1e-5,
                     dp_noise: str = "local", classifier: str = "ridge",
                     lda_shrink: float = 0.1, verbose: bool = False,
                     dp_proj: int | None = None, dp_center: bool = False,
                     personal: bool = False, lam_grid: tuple | None = None) -> dict:
    """
    mode         fed: clinics exchange (encrypted) statistics; local: no exchange.
    label_space  disjoint: different specialties; shared: one specialty, common classes.
    classifier   ridge: statistics (G, C); proto: only C (class sums), prediction by
                 cosine to the class sum, sensitivity 1 instead of sqrt(2);
                 lda: (G, C) and class counts, linear discriminant analysis with
                 covariance shrinkage lda_shrink, sensitivity sqrt(3). Meant for
                 runs without DP: noise in the class means makes it worse than
                 ridge on small clinics.
    dp_eps       None: no DP; otherwise (dp_eps, dp_delta)-DP per image via Gaussian
                 noise added to the statistics before encryption.
    dp_noise     local: every clinic adds the full sigma (protects against everyone);
                 distributed: every clinic adds sigma/sqrt(n-1), so the sum of the
                 other n-1 clinics carries sigma; this protects against one curious
                 clinic only together with encryption.
    dp_proj      with DP: the features are first multiplied by a fixed random Gaussian matrix
                 (public seed, independent of the data, so it costs no privacy) down to dp_proj
                 dimensions; the statistics, and therefore the noise, shrink from d^2 to dp_proj^2
                 numbers. None: no projection.
    dp_center    with DP: before the first task the clinics add, through the same aggregator, the sum
                 of their normalised task-1 features and their image count with Gaussian noise of
                 their own (1/9 of the privacy budget in zCDP terms; the noise of the statistics
                 grows by 6 %); every feature is then normalised, centred on that noisy mean and
                 normalised again. The [CLS] features of a ViT share a large common direction, so
                 after centring the class differences fill more of the unit length and the same
                 noise hurts less. The total guarantee stays (dp_eps, dp_delta).
    personal     fed only: every clinic keeps its own exact statistics S_own next to the decrypted
                 sum S and uses S_own + beta (S - S_own): beta = 0 is working alone, beta = 1 the
                 federated model. beta in BETAS is chosen per clinic and task on 20 % of the clinic's
                 own training images held out from the statistics it fits for the choice (the final
                 model uses all of them). Under DP the noise sits only in S - S_own, so a clinic can
                 turn the exchange down when the noise outweighs the other clinics' data. It is a
                 post-processing of the DP release on the clinic's own data: no privacy cost.
    lam_grid     every clinic chooses its ridge strength from lam_grid on the same 20 % of its own
                 held-out images (with personal=True jointly with beta; the noise term is added to
                 every value of the grid). Works without exchange too (mode="local"), so working
                 alone gets the same choice and no help from the test images. None: lam fixed.
    Encryption follows cfg.crypto_mode: plaintext | ckks | threshold.
    """
    if dp_proj and dp_eps is not None and dp_proj < clients_data[0].tasks[0].X_train.shape[1]:
        clients_data = random_projection(clients_data, dp_proj)
    n = len(clients_data)
    T = cfg.n_tasks
    d = clients_data[0].tasks[0].X_train.shape[1]

    if label_space == "shared":
        offs = [0] * n
        K = max(cd.n_classes_all for cd in clients_data)
    else:
        offs, K = [], 0
        for cd in clients_data:
            offs.append(K)
            K += cd.n_classes_all

    agg = None
    if mode == "fed":
        if cfg.crypto_mode == "threshold":
            from .mhe import ThresholdAggregator
            agg = ThresholdAggregator(n, log_smudge=int(getattr(cfg, "log_smudge", 64)),
                                      log_scale=int(getattr(cfg, "log_scale", 100)),
                                      threshold=getattr(cfg, "threshold_t", None),
                                      offline=getattr(cfg, "offline", ()),
                                      sign=bool(getattr(cfg, "sign_updates", False)))
        else:
            agg = Aggregator(cfg, mode=cfg.crypto_mode)
    G = [np.zeros((d, d)) for _ in range(n)]
    C = [np.zeros((d, K)) for _ in range(n)]

    if classifier not in ("ridge", "proto", "lda"):
        raise ValueError(f"unknown classifier: {classifier}")
    proto = classifier == "proto"
    lda = classifier == "lda"
    N = [np.zeros(K) for _ in range(n)]
    n_stat = d * K if proto else packed_size(d, K)
    sens = 1.0 if proto else SENSITIVITY_LDA if lda else SENSITIVITY
    sigma = 0.0
    eps_real = None
    z_center = None
    if dp_eps is not None:
        z = noise_for_epsilon(1.0, 1, dp_delta, dp_eps)
        eps_real = epsilon(1.0, z, 1, dp_delta)[0]
        if dp_center:
            # two Gaussian releases per image: 1/z^2 = 1/z_s^2 + 1/z_c^2 (RDP/zCDP composition), z_c = 3 z
            z_center = 3.0 * z
            z = z / math.sqrt(1.0 - 1.0 / 9.0)
        sigma = z * sens
    per_client_sigma = sigma
    if sigma > 0 and mode == "fed" and dp_noise == "distributed":
        if n < 3:
            raise ValueError("distributed noise needs at least 3 clinics")
        per_client_sigma = sigma / math.sqrt(n - 1)
    sigma_sum = per_client_sigma * (math.sqrt(n) if mode == "fed" else 1.0)
    noise_rngs = [np.random.default_rng(cfg.seed * 1000 + 57 + i) for i in range(n)]

    if z_center is not None:
        # noisy mean of the normalised task-1 features: sum (sensitivity 1) and count (sensitivity 1)
        sc = z_center * math.sqrt(2.0)
        sc_client = sc / math.sqrt(n - 1) if (mode == "fed" and dp_noise == "distributed") else sc
        rng_c = [np.random.default_rng(cfg.seed * 1000 + 91 + i) for i in range(n)]
        parts = []
        for i, cd in enumerate(clients_data):
            F0 = feature_map(cd.tasks[0].X_train)
            parts.append(np.concatenate([F0.sum(0), [len(F0)]]) + rng_c[i].normal(0.0, sc_client, d + 1))
        if mode == "fed":
            tot = (agg.aggregate(parts) * n)
            mus = [tot[:d] / max(1.0, tot[d])] * n
        else:
            mus = [p_[:d] / max(1.0, p_[d]) for p_ in parts]
        import copy
        centred = []
        for cd, mu in zip(clients_data, mus):
            c = copy.deepcopy(cd)
            for tk in c.tasks:
                tk.X_train = feature_map(tk.X_train) - mu
                tk.X_test = feature_map(tk.X_test) - mu
            centred.append(c)
        clients_data = centred

    personal = personal and mode == "fed"
    lams = tuple(lam_grid) if lam_grid else (lam,)
    choose = personal or lam_grid is not None
    # beta values a clinic may choose; beta = 1 (fed) and the own noisy statistics (local) are the
    # ordinary models
    beta_set = BETAS if personal else (1.0,)
    if choose:
        Go = [np.zeros((d, d)) for _ in range(n)]        # own statistics, all own images
        Co = [np.zeros((d, K)) for _ in range(n)]
        No = [np.zeros(K) for _ in range(n)]
        Gt = [np.zeros((d, d)) for _ in range(n)]        # own statistics without the held-out images
        Ct = [np.zeros((d, K)) for _ in range(n)]
        Nt = [np.zeros(K) for _ in range(n)]
        Fv = [[] for _ in range(n)]                      # held-out own images (features, labels)
        yv = [[] for _ in range(n)]
        val_rngs = [np.random.default_rng(cfg.seed * 1000 + 313 + i) for i in range(n)]
        betas = [[] for _ in range(n)]
        lam_ch = [[] for _ in range(n)]

    def fit(Gm, Cm, Nm, seen, lam_):
        if lda:
            W_, b_ = lda_weights(Gm, Cm[:, seen], Nm[seen], lda_shrink,
                                 2.0 * (lam_ - lam) / max(1.0, Nm[seen].sum()))
            return W_, b_
        return _weights(Gm, Cm[:, seen], lam_, proto), 0.0

    R = np.zeros((T, T), dtype=np.float64)
    cond_max = 0.0
    n_exchanges = 0
    lam_eff = lam
    for t in range(T):
        packed = []
        for i, cd in enumerate(clients_data):
            tk = cd.tasks[t]
            F = feature_map(tk.X_train)
            y = np.asarray(tk.global_classes, dtype=np.int64)[tk.y_train] + offs[i]
            Gi, Ci = client_stats(F, y, K)
            if choose:
                Go[i] += Gi
                Co[i] += Ci
                No[i] += np.bincount(y, minlength=K)
                hold = val_rngs[i].random(len(y)) < 0.2
                Gv, Cv = client_stats(F[hold], y[hold], K)
                Gt[i] += Gi - Gv
                Ct[i] += Ci - Cv
                Nt[i] += np.bincount(y[~hold], minlength=K)
                Fv[i].append(F[hold])
                yv[i].append(y[hold])
            v = Ci.reshape(-1) if proto else pack(Gi, Ci)
            if lda:
                v = np.concatenate([v, np.bincount(y, minlength=K).astype(np.float64)])
            if per_client_sigma > 0:
                v = v + noise_rngs[i].normal(0.0, per_client_sigma, v.shape)
            packed.append(v)

        if mode == "fed":
            total = agg.aggregate(packed) * n
            n_exchanges += 1
            dG, dC = _unpack_any(total, d, K, proto)
            for i in range(n):
                G[i] += dG
                C[i] += dC
                if lda:
                    N[i] += total[n_stat:n_stat + K]
        else:
            for i in range(n):
                dG, dC = _unpack_any(packed[i], d, K, proto)
                G[i] += dG
                C[i] += dC
                if lda:
                    N[i] += packed[i][n_stat:n_stat + K]

        # DP noise makes G indefinite; the spectral norm of a symmetric Gaussian
        # matrix is about 2 sigma sqrt(d), and the noise accumulates over tasks.
        lam_eff = lam + 2.0 * sigma_sum * math.sqrt(d * (t + 1))

        models = {}
        for i, cd in enumerate(clients_data):
            seen = sorted({c + offs[i] for tt in cd.tasks[: t + 1] for c in tt.global_classes})
            if not choose:
                models[i] = fit(G[i], C[i], N[i], seen, lam_eff)
                continue
            # the other clinics' part (with all the DP noise) is the same for the choice and the model;
            # in local mode it is the clinic's own DP noise (zero without DP)
            oG, oC, oN = G[i] - Go[i], C[i] - Co[i], N[i] - No[i]
            Fvi, yvi = np.concatenate(Fv[i]), np.concatenate(yv[i])
            best = None
            for beta in sorted(beta_set, reverse=True):   # ties: the larger beta (the exchange)
                for lam0 in lams:                          # ties: the first value of the grid
                    lam_b = lam0 + beta * (lam_eff - lam)
                    W_, b_ = fit(Gt[i] + beta * oG, Ct[i] + beta * oC, Nt[i] + beta * oN, seen, lam_b)
                    sc = _val_score(Fvi @ W_ + b_, np.searchsorted(seen, yvi), classifier)
                    if best is None or sc > best[0] + 1e-12:
                        best = (sc, beta, lam0)
            _, beta, lam0 = best
            betas[i].append(beta)
            lam_ch[i].append(lam0)
            models[i] = fit(Go[i] + beta * oG, Co[i] + beta * oC, No[i] + beta * oN, seen,
                            lam0 + beta * (lam_eff - lam))

        for j in range(t + 1):
            accs = []
            for i, cd in enumerate(clients_data):
                seen = sorted({c + offs[i] for tt in cd.tasks[: t + 1]
                               for c in tt.global_classes})
                tk = cd.tasks[j]
                if len(tk.X_test) == 0:
                    accs.append(0.0)
                    continue
                # LDA: twice the noise bound keeps the covariance well away from singular
                W, bias = models[i]
                S = feature_map(tk.X_test) @ W + bias
                pred = np.asarray(seen)[np.argmax(S, axis=1)]
                yt = np.asarray(tk.global_classes, dtype=np.int64)[tk.y_test] + offs[i]
                accs.append(float((pred == yt).mean()))
                if j == t and i == 0 and classifier == "ridge":
                    cond_max = max(cond_max, float(np.linalg.cond(G[i] + lam_eff * np.eye(d))))
            R[t, j] = float(np.mean(accs))
        if verbose:
            print(f"  [analytic, task {t}] " +
                  "  ".join(f"T{j}={R[t, j]:.3f}" for j in range(t + 1)))

    res = summarize(R)
    res["mode"] = mode
    res["label_space"] = label_space
    res["lam"] = lam
    res["lam_final"] = lam_eff
    res["classifier"] = classifier
    res["stat_floats"] = n_stat + (K if lda else 0)
    res["cond_max"] = cond_max
    res["exchanges"] = n_exchanges
    if personal:
        res["personal_beta"] = [[float(b) for b in bs] for bs in betas]
    if lam_grid is not None:
        res["lam_chosen"] = [[float(v) for v in ls] for ls in lam_ch]
    res["dp"] = (None if dp_eps is None else
                 {"eps": eps_real, "delta": dp_delta, "sigma": sigma,
                  "sigma_per_client": per_client_sigma, "noise": dp_noise,
                  "center": z_center is not None, "proj": dp_proj})
    if agg is not None:
        res["comm"] = agg.stats.summary()
        res["backend"] = agg.backend_name()
        res["server_has_secret_key"] = (agg.server_has_secret_key()
                                        if cfg.crypto_mode in ("ckks", "threshold") else None)
        if cfg.crypto_mode in ("ckks", "threshold") and agg.real_ckks:
            res["drift"] = agg.drift_summary()
        if cfg.crypto_mode == "threshold":
            res["threshold"] = {"share_bytes": agg.share_bytes, "keygen_ms": agg.keygen_ms,
                                "log_smudge": agg.log_smudge, "log_scale": agg.log_scale,
                                "scheme": agg.scheme(), "offline": sorted(agg.offline)}
            # decrypting with one share fewer than required must give noise
            exact = agg.partial_decrypt(agg.t)
            part = agg.partial_decrypt(agg.t - 1)
            res["threshold"]["partial_corr"] = float(abs(np.corrcoef(part, exact)[0, 1]))
            # correlation of a random vector of length m is ~N(0, 1/m)
            res["threshold"]["partial_corr_bound"] = float(5.0 / np.sqrt(len(exact)))
            res["threshold"]["partial_rel_err"] = float(
                np.abs(part - exact).max() / (np.abs(exact).max() + 1e-12))
            agg.close()
    if lda:
        res["W_final"] = [np.vstack(lda_weights(G[i], C[i], N[i], lda_shrink,
                                                2.0 * (lam_eff - lam) / max(1.0, N[i].sum())))
                          for i in range(n)]
    else:
        res["W_final"] = [_weights(G[i], C[i], lam_eff, proto) for i in range(n)]
    return res


BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # weights of the other clinics' statistics (personal=True)


def _val_score(S, yi, classifier):
    """Validation score of the choice of beta (higher is better); continuous where the classifier
    allows it, because accuracy on a few dozen held-out images is mostly ties.
    ridge: minus the squared error to the one-hot targets (the loss ridge regression minimises);
    lda: mean log-posterior of the true class (the scores are log-likelihoods up to a constant);
    proto: accuracy (cosine scores have no calibrated scale)."""
    if len(yi) == 0:
        return 0.0
    if classifier == "ridge":
        # the scale is fitted first: under DP a larger beta brings a larger ridge penalty, which
        # shrinks all scores; that shrinkage does not change a single prediction
        Y = np.eye(S.shape[1])[yi]
        a = max(float((S * Y).sum()) / max(float((S * S).sum()), 1e-300), 0.0)
        return -float(((a * S - Y) ** 2).sum(1).mean())
    if classifier == "lda":
        Z = S - S.max(1, keepdims=True)
        return float((Z[np.arange(len(yi)), yi] - np.log(np.exp(Z).sum(1))).mean())
    return float((S.argmax(1) == yi).mean())


def _unpack_any(vec, d, K, proto):
    if proto:
        return np.zeros((d, d)), np.asarray(vec[:d * K], dtype=np.float64).reshape(d, K)
    return unpack(vec, d, K)


def _weights(G, C, lam, proto):
    if proto:
        return C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-12)
    return solve(G, C, lam)


def _auc(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    xs = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    pos = np.asarray(labels).astype(bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def membership_attack(X, y, seed: int, n_per_clinic: int, n_clinics: int = 3,
                      n_targets: int = 300, lam: float = 1e-2,
                      dp_eps: float | None = None, dp_delta: float = 1e-5,
                      dp_noise: str = "local") -> dict:
    """Membership inference by a curious participating clinic.

    After decryption the attacker (clinic 0) knows the summed statistics of the
    other clinics (S_G, S_C) and tests whether an image belonged to their data:

      loss        error of the others' model on the image
      leverage    f^T (S_G + lam I)^{-1} f
      proto       f^T S_C[:, y]
      calibrated  loss of a reference model trained on the attacker's own data
                  minus the loss of the others' model (difficulty calibration,
                  Watson et al., ICLR 2022)
      shadow      logistic rule trained on the attacker's own images, each added
                  to the sum (in) or not (out), applied to the targets

    Members are images of the other clinics; non-members are images of the same
    dataset that belong to no clinic. Reports AUC and TPR at 1% FPR (Carlini et
    al., S&P 2022) for every score.
    """
    rng = np.random.default_rng(seed)
    F = feature_map(X)
    y = np.asarray(y).astype(int).ravel()
    K = int(y.max()) + 1
    d = F.shape[1]
    need = n_clinics * n_per_clinic
    n_out = min(n_targets, len(y) - need)
    if n_out < 20:
        raise ValueError("too few images outside the clinics to serve as non-members")
    perm = rng.permutation(len(y))
    others = perm[n_per_clinic:need]
    outsiders = perm[need:need + n_out]
    members = rng.choice(others, min(n_targets, len(others)), replace=False)

    sigma = 0.0
    if dp_eps is not None:
        sigma = noise_for_epsilon(1.0, 1, dp_delta, dp_eps) * SENSITIVITY
        if dp_noise == "distributed":
            if n_clinics < 3:
                raise ValueError("distributed noise needs at least 3 clinics")
            sigma = sigma / math.sqrt(n_clinics - 1)
    SG = np.zeros((d, d))
    SC = np.zeros((d, K))
    for c in range(1, n_clinics):
        idx = perm[c * n_per_clinic:(c + 1) * n_per_clinic]
        v = pack(*client_stats(F[idx], y[idx], K))
        if sigma > 0:
            v = v + rng.normal(0.0, sigma, v.shape)
        g, cc = unpack(v, d, K)
        SG += g
        SC += cc
    lam_eff = lam + 2.0 * sigma * math.sqrt((n_clinics - 1) * d)
    A_inv = np.linalg.inv(SG + lam_eff * np.eye(d))
    W = A_inv @ SC

    tgt = np.concatenate([members, outsiders])
    lab = np.concatenate([np.ones(len(members)), np.zeros(len(outsiders))])
    Ft, yt = F[tgt], y[tgt]
    Y = np.zeros((len(tgt), K))
    Y[np.arange(len(tgt)), yt] = 1.0
    loss = ((Ft @ W - Y) ** 2).sum(1)
    lev = np.einsum("ij,jk,ik->i", Ft, A_inv, Ft)
    pr = (Ft * SC[:, yt].T).sum(1)

    own = perm[:n_per_clinic]
    Fo, yo = F[own], y[own]
    Yo = np.zeros((len(own), K))
    Yo[np.arange(len(own)), yo] = 1.0
    Go, Co = client_stats(Fo, yo, K)
    W_ref = np.linalg.solve(Go + max(lam_eff, lam) * np.eye(d), Co)
    loss_ref = ((Ft @ W_ref - Y) ** 2).sum(1)
    calibrated = loss_ref - loss

    n_sh = min(len(own), 200)
    sh = rng.choice(len(own), n_sh, replace=False)
    loss_out = ((Fo[sh] @ W - Yo[sh]) ** 2).sum(1)
    lev_out = np.einsum("ij,jk,ik->i", Fo[sh], A_inv, Fo[sh])
    # the shadow image is part of the reference model: use the leave-one-out residual
    ref_sh = ((Fo[sh] @ W_ref - Yo[sh]) ** 2).sum(1)
    Ao_inv = np.linalg.inv(Go + max(lam_eff, lam) * np.eye(d))
    ho = np.einsum("ij,jk,ik->i", Fo[sh], Ao_inv, Fo[sh])
    ref_sh = ref_sh / np.maximum(1.0 - ho, 1e-6) ** 2
    # adding one image to the sum (Sherman-Morrison)
    res_out = Fo[sh] @ W - Yo[sh]
    loss_in = (res_out ** 2).sum(1) / (1.0 + lev_out) ** 2
    lev_in = lev_out / (1.0 + lev_out)

    def feats(ls, lv, rf):
        return np.column_stack([np.log(ls + 1e-12), np.log(lv + 1e-12), np.log(rf + 1e-12),
                                np.ones(len(ls))])
    Xs = np.vstack([feats(loss_in, lev_in, ref_sh), feats(loss_out, lev_out, ref_sh)])
    ys = np.concatenate([np.ones(n_sh), np.zeros(n_sh)])
    mu, sd = Xs[:, :3].mean(0), Xs[:, :3].std(0) + 1e-9
    Xs[:, :3] = (Xs[:, :3] - mu) / sd
    w = np.zeros(4)
    for _ in range(300):
        pz = 1.0 / (1.0 + np.exp(-np.clip(Xs @ w, -30, 30)))
        w -= 0.5 * (Xs.T @ (pz - ys) / len(ys) + 1e-3 * w)
    Xt = feats(loss, lev, loss_ref)
    Xt[:, :3] = (Xt[:, :3] - mu) / sd
    shadow = Xt @ w

    def tpr_at(score, fpr=0.01):
        thr = np.quantile(score[lab == 0], 1.0 - fpr)
        return float((score[lab == 1] > thr).mean())

    scores = {"loss": -loss, "leverage": -lev, "proto": pr, "calibrated": calibrated,
              "shadow": shadow}
    out = {"n_members": int(len(members)), "n_outsiders": int(len(outsiders)), "sigma": sigma}
    for k, v in scores.items():
        out[f"auc_{k}"] = _auc(v, lab)
        out[f"tpr1_{k}"] = tpr_at(v)
    out["auc_best"] = max(abs(out[f"auc_{k}"] - 0.5) for k in scores) + 0.5
    out["tpr1_best"] = max(out[f"tpr1_{k}"] for k in scores)
    return out


_FEATURE_CACHE = {}


def random_projection(clients_data, k: int, seed: int = 12345):
    """Copies of the clinics' data with features multiplied by a fixed Gaussian matrix d x k / sqrt(k)
    (Johnson-Lindenstrauss); the matrix depends only on the public seed."""
    import copy
    d = clients_data[0].tasks[0].X_train.shape[1]
    P = np.random.default_rng(seed).standard_normal((d, k)) / math.sqrt(k)
    out = []
    for cd in clients_data:
        c = copy.deepcopy(cd)
        for t in c.tasks:
            t.X_train = np.asarray(t.X_train, dtype=np.float64) @ P
            t.X_test = np.asarray(t.X_test, dtype=np.float64) @ P
        out.append(c)
    return out


def build_single_specialty(features_path: str, name: str, seed: int, n_clinics: int,
                           n_per_clinic: int, n_tasks: int,
                           alpha: float | None = None, max_test: int = 500,
                           arrays=None, incremental: str = "auto"):
    """Split one dataset between n_clinics clinics of the same specialty (common test set).

    alpha=None gives every clinic the same class mix; otherwise class shares are
    drawn from Dirichlet(alpha) and every class keeps at least 3 images per clinic.
    arrays=(Xtr, ytr, Xte, yte) takes the data from memory instead of a file.
    incremental="data" makes every task a new portion of images of all classes.
    """
    from .data import build_client_tasks, load_features
    if arrays is not None:
        Xtr, ytr, Xte, yte = arrays
        ytr = np.asarray(ytr).astype(int).ravel()
        yte = np.asarray(yte).astype(int).ravel()
    else:
        key = (os.path.abspath(features_path), os.path.getmtime(features_path))
        if key not in _FEATURE_CACHE:
            _FEATURE_CACHE.clear()
            _FEATURE_CACHE[key] = load_features(features_path)
        data = _FEATURE_CACHE[key]
        Xtr = data[f"{name}_Xtr"]
        ytr = np.asarray(data[f"{name}_ytr"]).astype(int).ravel()
        Xte = data[f"{name}_Xte"]
        yte = np.asarray(data[f"{name}_yte"]).astype(int).ravel()
    if n_clinics * n_per_clinic > len(ytr) and alpha is None:
        raise ValueError(f"{name} has {len(ytr)} images, not enough for "
                         f"{n_clinics} clinics x {n_per_clinic}")
    rng = np.random.default_rng(seed)
    K = int(ytr.max()) + 1
    parts = []
    if alpha is None:
        perm = rng.permutation(len(ytr))
        for i in range(n_clinics):
            parts.append(perm[i * n_per_clinic:(i + 1) * n_per_clinic])
    else:
        used = np.zeros(len(ytr), dtype=bool)
        for i in range(n_clinics):
            p = rng.dirichlet(alpha * np.ones(K)) * 0.8 + 0.2 / K
            sel = []
            for c in range(K):
                cand = np.nonzero((ytr == c) & ~used)[0]
                reserve = 3 * (n_clinics - 1 - i)   # keep a rare class available for later clinics
                if len(cand) - reserve < 3:
                    raise ValueError(f"{name}: too few images of class {c} "
                                     f"for {n_clinics} clinics")
                k = min(len(cand) - reserve, max(3, int(round(p[c] * n_per_clinic))))
                ch = rng.choice(cand, k, replace=False)
                used[ch] = True
                sel.append(ch)
            parts.append(np.concatenate(sel))
    return [build_client_tasks(Xtr[idx], ytr[idx], Xte, yte, n_tasks, i, f"{name}_{i}",
                               10 ** 9, max_test, np.random.default_rng(seed + i), incremental)
            for i, idx in enumerate(parts)]
