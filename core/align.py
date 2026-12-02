"""Gradient-trained classifier with alignment (iterative exchange on fixed features).

The iterative method trains a linear head by Adam and, in federated mode,
averages the head updates of the clinics every round (encrypted like the
prompt pool). Trained task by task with the logits of other tasks masked, such
a head is never calibrated across tasks. Classifier alignment (Zhang et al.,
SLCA, ICCV 2023) removes this: after each task a clinic stores the class means
and the pooled within-class covariance of its own features, then retrains the
head on Gaussian pseudo-features of all classes seen so far. Images of old
tasks are not kept and the statistics never leave the clinic.

The features must not change between tasks (frozen backbone, or a prompt pool
frozen after the first task), otherwise the stored statistics go stale.
"""
from __future__ import annotations

import numpy as np

from .analytic import feature_map
from .crypto import Aggregator
from .metrics import summarize
from .pool import AdamState


class _Head:
    def __init__(self, K: int, d: int, train_cfg, rng: np.random.Generator):
        self.K, self.d, self.cfg, self.rng = K, d, train_cfg, rng
        self.W = rng.normal(0.0, 0.01, (K, d))
        self.b = np.zeros(K)
        self.mu: dict[int, np.ndarray] = {}
        self.scatter = np.zeros((d, d))
        self.n = 0
        self.reset_optimizer()

    def reset_optimizer(self):
        self.opt = (AdamState(self.W.shape, self.cfg), AdamState(self.b.shape, self.cfg))

    def vector(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b])

    def load(self, v: np.ndarray):
        self.W = v[:self.K * self.d].reshape(self.K, self.d).copy()
        self.b = v[self.K * self.d:].copy()

    def scores(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        s = X @ self.W.T + self.b
        s[:, ~mask] = -np.inf
        return s

    def step(self, X: np.ndarray, y: np.ndarray, mask: np.ndarray):
        s = self.scores(X, mask)
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(y)), y] -= 1.0
        p /= len(y)
        self.opt[0].step(self.W, p.T @ X, self.cfg.lr)
        self.opt[1].step(self.b, p.sum(axis=0), self.cfg.lr)

    def store_statistics(self, X: np.ndarray, y: np.ndarray):
        for c in np.unique(y):
            Xc = X[y == c]
            m = Xc.mean(axis=0)
            self.mu[int(c)] = m
            self.scatter += (Xc - m).T @ (Xc - m)
            self.n += len(Xc)

    def sampler(self, shrink: float):
        classes = np.array(sorted(self.mu))
        M = np.stack([self.mu[c] for c in classes])
        cov = self.scatter / max(1, self.n - len(classes))
        cov = (1.0 - shrink) * cov + shrink * np.trace(cov) / self.d * np.eye(self.d)
        L = np.linalg.cholesky(cov + 1e-10 * np.eye(self.d))
        mask = np.zeros(self.K, dtype=bool)
        mask[classes] = True

        def draw(batch: int):
            i = self.rng.integers(len(classes), size=batch)
            return M[i] + self.rng.standard_normal((batch, self.d)) @ L.T, classes[i]
        return draw, mask


def run_aligned_fcl(cfg, clients_data, mode: str = "fed", align: bool = True,
                    align_rounds: int | None = None, shrink: float = 0.1,
                    verbose: bool = False) -> dict:
    """Class-incremental learning of a linear head on fixed features.

    mode          fed: head updates are averaged every round (cfg.crypto_mode);
                  local: no exchange.
    align         retrain the head on Gaussian pseudo-features after every task.
    align_rounds  rounds of the alignment phase (default: cfg.train.rounds_per_task).

    Clinics of one specialty are assumed (common label space).
    """
    n, T, tc = len(clients_data), cfg.n_tasks, cfg.train
    d = clients_data[0].tasks[0].X_train.shape[1]
    K = max(cd.n_classes_all for cd in clients_data)
    if align_rounds is None:
        align_rounds = tc.rounds_per_task
    rng = np.random.default_rng(cfg.seed)
    heads = [_Head(K, d, tc, np.random.default_rng(cfg.seed * 1000 + 11 + i)) for i in range(n)]
    agg = None
    if mode == "fed":
        agg = Aggregator(cfg, mode=cfg.crypto_mode)
        for h in heads[1:]:
            h.load(heads[0].vector())

    def exchange(before):
        avg = agg.aggregate([h.vector() - b for h, b in zip(heads, before)])
        for h, b in zip(heads, before):
            h.load(b + avg)

    R = np.zeros((T, T))
    n_rounds = 0
    for t in range(T):
        data = []
        for cd in clients_data:
            tk = cd.tasks[t]
            gc = np.asarray(tk.global_classes, dtype=np.int64)
            mask = np.zeros(K, dtype=bool)
            mask[gc] = True
            data.append((feature_map(tk.X_train), gc[np.asarray(tk.y_train, dtype=np.int64)], mask))
        for _ in range(tc.rounds_per_task):
            before = [h.vector() for h in heads]
            for h, (X, y, mask) in zip(heads, data):
                for _ in range(tc.batches_per_round if len(X) else 0):
                    pick = rng.choice(len(X), min(tc.batch_size, len(X)), replace=False)
                    h.step(X[pick], y[pick], mask)
            if agg is not None:
                exchange(before)
            n_rounds += 1
        if align:
            for h, (X, y, _) in zip(heads, data):
                if len(X):
                    h.store_statistics(X, y)
                h.reset_optimizer()
            samplers = [h.sampler(shrink) for h in heads]
            for _ in range(align_rounds):
                before = [h.vector() for h in heads]
                for h, (draw, mask) in zip(heads, samplers):
                    for _ in range(tc.batches_per_round):
                        X, y = draw(tc.batch_size)
                        h.step(X, y, mask)
                if agg is not None:
                    exchange(before)
                n_rounds += 1
            for h in heads:
                h.reset_optimizer()

        for j in range(t + 1):
            accs = []
            for h, cd in zip(heads, clients_data):
                tk = cd.tasks[j]
                if len(tk.X_test) == 0:
                    accs.append(0.0)
                    continue
                seen = np.zeros(K, dtype=bool)
                seen[sorted({c for tt in cd.tasks[: t + 1] for c in tt.global_classes})] = True
                pred = h.scores(feature_map(tk.X_test), seen).argmax(axis=1)
                yt = np.asarray(tk.global_classes, dtype=np.int64)[tk.y_test]
                accs.append(float((pred == yt).mean()))
            R[t, j] = float(np.mean(accs))
        if verbose:
            print(f"  [aligned head, task {t}] " + "  ".join(f"T{j}={R[t, j]:.3f}" for j in range(t + 1)))

    res = summarize(R)
    res.update({"mode": mode, "align": align, "align_rounds": align_rounds if align else 0,
                "lr": tc.lr, "head_floats": K * d + K, "exchanges": n_rounds if agg is not None else 0})
    if agg is not None:
        res["comm"] = agg.stats.summary()
        res["backend"] = agg.backend_name()
        if cfg.crypto_mode == "ckks" and agg.real_ckks:
            res["drift"] = agg.drift_summary()
            res["server_has_secret_key"] = agg.server_has_secret_key()
    res["W_final"] = [np.vstack([h.W.T, h.b]) for h in heads]
    return res
