#!/usr/bin/env python3
"""Full L2P: the selected prompts pass through the frozen ViT-Tiny.

core/pool.py adds the prompts to a precomputed feature. Here, as in L2P
(Wang et al., CVPR 2022), the prompts selected by key are inserted into the
token sequence of ViT-Tiny and pass through all 12 blocks; the head reads the
mean of the output prompt tokens. Pool size, exchange and aggregation are the
same as in method 1 (10 slots, 11 520 values, core/crypto.py).

Compares training the pool with exchange (fed) and without (local); for the
same splits method 2 on the CLS features is computed as a reference. With
--hybrid the pool is trained on the first task only, frozen, and method 2
runs on the prompt-adapted features. With --classifiers the same frozen pool is
followed by every classifier (ridge, LDA, gradient head with and without
alignment) on the original and on the prompt-adapted features, which isolates
the contribution of the pool. With --aligned the pool is trained with exchange
on every task (at a reduced rate after the first one) and the head is aligned
after each task on class statistics kept by the clinic. Deep prompts in the
scenario where every task brings new images of all classes are in deep_prompts.py.

Requires torch, timm, medmnist and a GPU; MedMNIST images are downloaded.

    python experiments/l2p_real.py --seeds 1 2 3
    python experiments/l2p_real.py --hybrid --modes fed local
    python experiments/l2p_real.py --classifiers
    python experiments/l2p_real.py --aligned --slow 0 0.1 1

Results are appended to results/l2p_real/l2p_real.json (finished runs are skipped).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

from core.align import run_aligned_fcl  # noqa: E402
from core.analytic import build_single_specialty, run_analytic_fcl  # noqa: E402
from core.config import ExperimentConfig, TrainConfig  # noqa: E402
from core.crypto import Aggregator  # noqa: E402
from core.data import build_client_tasks  # noqa: E402
from core.datasets import FEDERATIONS  # noqa: E402
from core.metrics import summarize  # noqa: E402
from core.profile import features_file  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_images(flag: str, n_train: int = 3000, n_test: int = 800, n_val: int = 0):
    """The images behind the feature file, in the same order as scripts/prepare_features.py.
    With n_val > 0 images of the validation split are appended."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import medmnist_images as MI
    out = []
    for split, limit in (("train", n_train), ("test", n_test)) + ((("val", n_val),) if n_val else ()):
        ds, n_all = MI.medmnist_split(flag, split)
        idx = np.random.default_rng(0).choice(n_all, min(limit, n_all), replace=False)
        # v1: the 28x28 images, PIL resize to 224, 3 channels; v2: native 224x224 (core/profile.py)
        out += [MI.images(flag, split, idx, ds), ds.labels[idx].astype(np.int64).ravel()]
    return out                                   # Itr, ytr, Ite, yte (, Ival, yval)


def to_input(u8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,224,224,3] -> normalised tensor [B,3,224,224]."""
    x = u8.permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.5


class Backbone:
    """Frozen ViT (core/profile.py: ViT-Tiny in v1, ViT-Small in v2) that accepts extra prompt tokens."""

    def __init__(self):
        import timm

        from core.profile import BACKBONE
        self.m = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
        self.m.eval().to(DEV)
        for p in self.m.parameters():
            p.requires_grad = False

    def tokens(self, u8):
        m = self.m
        return m._pos_embed(m.patch_embed(to_input(u8)))          # [B,197,192]

    def forward(self, u8, prompts=None):
        """prompts: [B,P,192] or None; returns (CLS, mean of the output prompt tokens)."""
        m = self.m
        x = self.tokens(u8)
        P = 0
        if prompts is not None:
            P = prompts.shape[1]
            x = torch.cat([x[:, :1], prompts.to(x.dtype), x[:, 1:]], dim=1)
        x = m.norm_pre(x)
        x = m.blocks(x)
        x = m.norm(x)
        return x[:, 0], (x[:, 1:1 + P].mean(1) if P else None)

    def forward_deep(self, u8, prompts):
        """prompts: [12,p,192], one set per block, shared by the batch, or
        [B,12,p,192] with a separate set for every image; returns CLS."""
        m = self.m
        x = m.norm_pre(self.tokens(u8))
        p = prompts.shape[-2]
        for i, blk in enumerate(m.blocks):
            pr = (prompts[:, i].to(x.dtype) if prompts.dim() == 4
                  else prompts[i].to(x.dtype).expand(len(u8), -1, -1))
            x = blk(torch.cat([x[:, :1], pr, x[:, 1:] if i == 0 else x[:, 1 + p:]], dim=1))
        return m.norm(x)[:, 0]

    @torch.no_grad()
    def cls_features(self, u8_all, batch=256):
        out = []
        for s in range(0, len(u8_all), batch):
            with torch.autocast("cuda", enabled=(DEV == "cuda")):
                c, _ = self.forward(u8_all[s:s + batch])
            out.append(Fn.normalize(c.float(), dim=1))
        return torch.cat(out)


class Clinic:
    def __init__(self, cd, itr, ite, qtr, qte, pcfg, lr, lam, seed, feature):
        g = torch.Generator().manual_seed(seed)
        self.cd, self.pcfg, self.lam, self.feature = cd, pcfg, lam, feature
        self.itr, self.ite, self.qtr, self.qte = itr, ite, qtr, qte
        self.keys = (torch.randn(pcfg.M, pcfg.D_k, generator=g) * 0.02).to(DEV).requires_grad_()
        self.prompts = (torch.randn(pcfg.M, pcfg.L_p, pcfg.D, generator=g) * 0.02).to(DEV).requires_grad_()
        K = cd.n_classes_all
        self.W = (torch.randn(K, pcfg.D, generator=g) * 0.01).to(DEV).requires_grad_()
        self.b = torch.zeros(K, device=DEV, requires_grad=True)
        self.opt = torch.optim.Adam([self.keys, self.prompts, self.W, self.b], lr=lr)
        self.usage = np.zeros(pcfg.M)

    def select(self, q):
        sims = Fn.normalize(q, dim=1) @ Fn.normalize(self.keys, dim=1).T
        idx = sims.topk(self.pcfg.N, dim=1).indices                # [B,N]
        return idx, sims

    def logits(self, bb, u8, q):
        idx, sims = self.select(q)
        pr = self.prompts[idx].reshape(len(u8), -1, self.pcfg.D)    # [B,N*Lp,D]
        cls, pm = bb.forward(u8, pr)
        z = pm if self.feature == "prompt" else cls
        return z.float() @ self.W.T + self.b, idx, sims

    def train_step(self, bb, rows, mask):
        u8, q = self.itr[rows], self.qtr[rows]
        y = self._y[rows]
        with torch.autocast("cuda", enabled=(DEV == "cuda")):
            lg, idx, sims = self.logits(bb, u8, q)
        lg = lg.masked_fill(~mask[None, :], -1e9)
        loss = Fn.cross_entropy(lg, y) + self.lam * (1.0 - sims.gather(1, idx)).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.usage += np.bincount(idx.detach().cpu().numpy().ravel(), minlength=self.pcfg.M)
        return float(loss.detach())

    @torch.no_grad()
    def evaluate(self, bb, rows, y, mask, batch=256):
        if len(rows) == 0:
            return 0.0
        ok = 0
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            with torch.autocast("cuda", enabled=(DEV == "cuda")):
                lg, _, _ = self.logits(bb, self.ite[r], self.qte[r])
            lg = lg.masked_fill(~mask[None, :], -1e9)
            ok += int((lg.argmax(1) == y[s:s + batch]).sum())
        return ok / len(rows)

    @torch.no_grad()
    def features(self, bb, rows, test=False, batch=256):
        """Head inputs for the given images with the current pool."""
        out = []
        img, q = (self.ite, self.qte) if test else (self.itr, self.qtr)
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            idx, _ = self.select(q[r])
            pr = self.prompts[idx].reshape(len(r), -1, self.pcfg.D)
            with torch.autocast("cuda", enabled=(DEV == "cuda")):
                cls, pm = bb.forward(img[r], pr)
            out.append((pm if self.feature == "prompt" else cls).float())
        return torch.cat(out)

    def head_vec(self):
        return torch.cat([self.W.detach().reshape(-1), self.b.detach()]).double().cpu().numpy()

    def set_head(self, vec):
        n = self.W.numel()
        with torch.no_grad():
            self.W.copy_(torch.from_numpy(vec[:n]).float().reshape(self.W.shape))
            self.b.copy_(torch.from_numpy(vec[n:]).float())

    def pool_vec(self):
        return torch.cat([self.keys.detach().reshape(-1),
                          self.prompts.detach().reshape(-1)]).double().cpu().numpy()

    def set_pool(self, vec):
        ks = self.pcfg.keys_size
        with torch.no_grad():
            self.keys.copy_(torch.from_numpy(vec[:ks]).float().reshape(self.keys.shape))
            self.prompts.copy_(torch.from_numpy(vec[ks:]).float().reshape(self.prompts.shape))


def _index_clients(setup, seed, n_tasks, data, incremental="auto"):
    """Clients whose task arrays hold row indices into data[flag] = (Itr, ytr, Ite, yte, Qtr, Qte)."""
    kind = setup["kind"]
    if kind == "specialties":
        rng = np.random.default_rng(seed)               # as in core.data.build_federation
        out = []
        for i, (name, flag) in enumerate(setup["clients"]):
            _, ytr, _, yte = data[flag][:4]
            cd = build_client_tasks(np.arange(len(ytr))[:, None], ytr,
                                    np.arange(len(yte))[:, None], yte,
                                    n_tasks, i, name, 2000, 500, rng)
            out.append((cd, flag))
        return out
    flag = setup["flag"]
    _, ytr, _, yte = data[flag][:4]
    cds = build_single_specialty(None, flag, seed, setup.get("clinics", 3), setup["n"], n_tasks, setup["alpha"],
                                 arrays=(np.arange(len(ytr))[:, None], ytr,
                                         np.arange(len(yte))[:, None], yte), incremental=incremental)
    return [(cd, flag) for cd in cds]


def _rows(X):
    return torch.from_numpy(np.asarray(X)[:, 0].astype(np.int64)).to(DEV)


def _feature_clients(clients, data):
    """The same splits with CLS features instead of row indices."""
    out = []
    for cd, flag in clients:
        Qtr, Qte = data[flag][4].cpu().numpy(), data[flag][5].cpu().numpy()
        c = copy.deepcopy(cd)
        for t in c.tasks:
            t.X_train = Qtr[t.X_train[:, 0].astype(int)]
            t.X_test = Qte[t.X_test[:, 0].astype(int)]
        out.append(c)
    return out


def run_l2p(bb, clients, data, seed, mode, lr, n_tasks, rounds, batches, batch,
            feature="prompt", crypto="plaintext", lam=0.5, log=None, train_tasks=None,
            return_clinics=False):
    """train_tasks: number of leading tasks to train (default: all)."""
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil", crypto_mode=crypto)
    cfg.train = TrainConfig(lr=lr, rounds_per_task=rounds, batches_per_round=batches,
                            batch_size=batch)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cl = []
    for cd, flag in clients:
        Itr, _, Ite, _, Qtr, Qte = data[flag]
        cl.append(Clinic(cd, Itr, Ite, Qtr, Qte, cfg.pool, lr, lam, seed + 100, feature))
    if mode == "fed":                      # common initial pool, as in core/federation.py
        v0 = cl[0].pool_vec()
        for c in cl:
            c.set_pool(v0)
    agg = Aggregator(cfg, mode=crypto)
    R = np.zeros((n_tasks, n_tasks))
    t0 = time.time()
    for t in range(n_tasks if train_tasks is None else train_tasks):
        prep = []
        for c in cl:
            tk = c.cd.tasks[t]
            gc = torch.tensor(tk.global_classes, device=DEV)
            mask = torch.zeros(c.cd.n_classes_all, dtype=torch.bool, device=DEV)
            mask[gc] = True
            rows = _rows(tk.X_train)
            c._y = torch.zeros(len(c.itr), dtype=torch.long, device=DEV)
            c._y[rows] = gc[torch.from_numpy(tk.y_train).to(DEV)]
            prep.append((rows, mask))
        for _ in range(rounds):
            before = [c.pool_vec() for c in cl]
            for c, (rows, mask) in zip(cl, prep):
                if len(rows) == 0:
                    continue
                for _ in range(batches):
                    bs = min(batch, len(rows))
                    pick = torch.from_numpy(rng.choice(len(rows), bs, replace=False)).to(DEV)
                    c.train_step(bb, rows[pick], mask)
            if mode == "fed":
                avg = agg.aggregate([c.pool_vec() - b for c, b in zip(cl, before)])
                for c, b in zip(cl, before):
                    c.set_pool(b + avg)
        for j in range(t + 1):
            accs = []
            for c in cl:
                seen = sorted({k for tt in c.cd.tasks[: t + 1] for k in tt.global_classes})
                mask = torch.zeros(c.cd.n_classes_all, dtype=torch.bool, device=DEV)
                mask[torch.tensor(seen, device=DEV)] = True
                tk = c.cd.tasks[j]
                y = torch.tensor(tk.global_classes, device=DEV)[torch.from_numpy(tk.y_test).to(DEV)]
                accs.append(c.evaluate(bb, _rows(tk.X_test), y, mask))
            R[t, j] = float(np.mean(accs))
        if log:
            log(f"    task {t}: " + " ".join(f"T{j}={R[t, j]:.3f}" for j in range(t + 1)))
    res = summarize(R)
    res.update({"mode": mode, "lr": lr, "seed": seed, "feature": feature,
                "seconds": time.time() - t0, "backend": agg.backend_name()})
    if crypto == "ckks" and agg.real_ckks:
        res["drift"] = agg.drift_summary()
        res["server_has_secret_key"] = agg.server_has_secret_key()
    if return_clinics:
        res["clinics"] = cl
    return res


def run_l2p_aligned(bb, clients, data, seed, lr, n_tasks, rounds, batches, batch, head_lr,
                    slow=0.1, feature="cls", shrink=0.1, lam=0.5, log=None):
    """Method 1 with classifier alignment: pool and head are exchanged every round.

    The pool learns at rate lr on the first task and lr * slow afterwards (slow=0
    freezes it). After each task a clinic stores the class means and the pooled
    covariance of its current features and retrains the head on Gaussian
    pseudo-features of all seen classes; the statistics stay in the clinic.
    """
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil")
    cfg.train = TrainConfig(lr=lr, rounds_per_task=rounds, batches_per_round=batches, batch_size=batch)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=DEV).manual_seed(seed)
    cl = []
    for cd, flag in clients:
        Itr, _, Ite, _, Qtr, Qte = data[flag]
        c = Clinic(cd, Itr, Ite, Qtr, Qte, cfg.pool, lr, lam, seed + 100, feature)
        c.opt = torch.optim.Adam([{"params": [c.keys, c.prompts], "lr": lr},
                                  {"params": [c.W, c.b], "lr": head_lr}])
        c.mu, c.scatter, c.n_stat = {}, torch.zeros(cfg.pool.D, cfg.pool.D, device=DEV), 0
        cl.append(c)
    for c in cl[1:]:
        c.set_pool(cl[0].pool_vec())
        c.set_head(cl[0].head_vec())
    agg = Aggregator(cfg, mode="plaintext")
    ks = cl[0].pool_vec().size

    def state(c):
        return np.concatenate([c.pool_vec(), c.head_vec()])

    def exchange(before):
        avg = agg.aggregate([state(c) - b for c, b in zip(cl, before)])
        for c, b in zip(cl, before):
            v = b + avg
            c.set_pool(v[:ks])
            c.set_head(v[ks:])

    R = np.zeros((n_tasks, n_tasks))
    t0 = time.time()
    for t in range(n_tasks):
        prep = []
        for c in cl:
            tk = c.cd.tasks[t]
            gc = torch.tensor(tk.global_classes, device=DEV)
            mask = torch.zeros(c.cd.n_classes_all, dtype=torch.bool, device=DEV)
            mask[gc] = True
            rows = _rows(tk.X_train)
            c._y = torch.zeros(len(c.itr), dtype=torch.long, device=DEV)
            c._y[rows] = gc[torch.from_numpy(tk.y_train).to(DEV)]
            c.opt.param_groups[0]["lr"] = lr if t == 0 else lr * slow
            prep.append((rows, mask))
        for _ in range(rounds):
            before = [state(c) for c in cl]
            for c, (rows, mask) in zip(cl, prep):
                for _ in range(batches if len(rows) else 0):
                    pick = torch.from_numpy(rng.choice(len(rows), min(batch, len(rows)),
                                                       replace=False)).to(DEV)
                    c.train_step(bb, rows[pick], mask)
            exchange(before)

        samplers = []
        for c, (rows, _) in zip(cl, prep):
            if len(rows):
                Z, y = c.features(bb, rows), c._y[rows]
                for k in y.unique().tolist():
                    Zk = Z[y == k]
                    c.mu[k] = Zk.mean(0)
                    c.scatter += (Zk - c.mu[k]).T @ (Zk - c.mu[k])
                    c.n_stat += len(Zk)
            classes = torch.tensor(sorted(c.mu), device=DEV)
            M = torch.stack([c.mu[int(k)] for k in classes])
            d = M.shape[1]
            cov = c.scatter / max(1, c.n_stat - len(classes))
            cov = (1 - shrink) * cov + shrink * torch.trace(cov) / d * torch.eye(d, device=DEV)
            L = torch.linalg.cholesky(cov + 1e-6 * torch.trace(cov) / d * torch.eye(d, device=DEV))
            seen = torch.zeros(c.cd.n_classes_all, dtype=torch.bool, device=DEV)
            seen[classes] = True
            samplers.append((classes, M, L, seen))
            c.head_opt = torch.optim.Adam([c.W, c.b], lr=head_lr)
        for _ in range(rounds):
            before = [state(c) for c in cl]
            for c, (classes, M, L, seen) in zip(cl, samplers):
                for _ in range(batches):
                    i = torch.randint(len(classes), (batch,), device=DEV, generator=g)
                    Z = M[i] + torch.randn(batch, M.shape[1], device=DEV, generator=g) @ L.T
                    lg = (Z @ c.W.T + c.b).masked_fill(~seen[None, :], -1e9)
                    loss = Fn.cross_entropy(lg, classes[i])
                    c.head_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    c.head_opt.step()
            exchange(before)

        for j in range(t + 1):
            accs = []
            for c in cl:
                seen = sorted({k for tt in c.cd.tasks[: t + 1] for k in tt.global_classes})
                mask = torch.zeros(c.cd.n_classes_all, dtype=torch.bool, device=DEV)
                mask[torch.tensor(seen, device=DEV)] = True
                tk = c.cd.tasks[j]
                y = torch.tensor(tk.global_classes, device=DEV)[torch.from_numpy(tk.y_test).to(DEV)]
                accs.append(c.evaluate(bb, _rows(tk.X_test), y, mask))
            R[t, j] = float(np.mean(accs))
        if log:
            log(f"    task {t}: " + " ".join(f"T{j}={R[t, j]:.3f}" for j in range(t + 1)))
    res = summarize(R)
    res.update({"lr": lr, "head_lr": head_lr, "slow": slow, "feature": feature, "seed": seed,
                "exchanges_per_task": 2 * rounds, "floats_per_exchange": int(ks + cl[0].head_vec().size),
                "seconds": time.time() - t0})
    return res


@torch.no_grad()
def adapted_features(bb, clinic, u8_all, q_all, batch=256):
    """Image features through ViT with the trained (then frozen) pool."""
    cls_, pm_ = [], []
    for s0 in range(0, len(u8_all), batch):
        u8, q = u8_all[s0:s0 + batch], q_all[s0:s0 + batch]
        idx, _ = clinic.select(q)
        pr = clinic.prompts[idx].reshape(len(u8), -1, clinic.pcfg.D)
        with torch.autocast("cuda", enabled=(DEV == "cuda")):
            c, pm = bb.forward(u8, pr)
        cls_.append(Fn.normalize(c.float(), dim=1))
        pm_.append(Fn.normalize(pm.float(), dim=1))
    c, pm = torch.cat(cls_).cpu().numpy(), torch.cat(pm_).cpu().numpy()
    return {"cls": c, "prompt": pm, "concat": np.hstack([c, pm]) / np.sqrt(2.0)}


def run_hybrid(bb, clients, data, seed, lr, n_tasks, rounds, batches, batch, kind,
               pool_mode="fed", log=None):
    """Stage 1: L2P on the first task (pool exchanged when pool_mode="fed").
    Stage 2: the pool is frozen and method 2 runs on the prompt-adapted features
    over all tasks. With pool_mode="local" every clinic has its own feature space,
    so statistics cannot be exchanged and only the local variant is computed.
    """
    r1 = run_l2p(bb, clients, data, seed, pool_mode, lr, n_tasks, rounds, batches, batch,
                 train_tasks=1, return_clinics=True, log=log)
    cl = r1.pop("clinics")
    ls = "disjoint" if kind == "specialties" else "shared"
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil")
    out = {"stage1_acc_task0": r1["R"][0][0], "pool_mode": pool_mode, "lr": lr}
    for feat in ("cls", "prompt", "concat"):
        fc = _adapted_clients(bb, cl, clients, data, feat)
        modes = ("local", "fed") if pool_mode == "fed" else ("local",)
        for m in modes:
            r = run_analytic_fcl(cfg, fc, mode=m, label_space=ls)
            out[f"{feat}_{m}"] = {"FAA": r["FAA"], "Forgetting": r["Forgetting"]}
    return out


def _adapted_clients(bb, clinics, clients, data, feat):
    """The same splits with features computed through the frozen pool of every clinic."""
    out = []
    for c, (cd, flag) in zip(clinics, clients):
        Itr, _, Ite, _, Qtr, Qte = data[flag]
        ftr = adapted_features(bb, c, Itr, Qtr)[feat]
        fte = adapted_features(bb, c, Ite, Qte)[feat]
        cc = copy.deepcopy(cd)
        for t in cc.tasks:
            t.X_train = ftr[t.X_train[:, 0].astype(int)]
            t.X_test = fte[t.X_test[:, 0].astype(int)]
        out.append(cc)
    return out


def classifiers_on(fc, seed, n_tasks, head_lr, rounds, batches, batch):
    """Every classifier on one set of fixed features (clinics of one specialty)."""
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil")
    cfg.train = TrainConfig(lr=head_lr, rounds_per_task=rounds, batches_per_round=batches,
                            batch_size=batch)
    out = {}
    for m in ("local", "fed"):
        for clf in ("ridge", "lda"):
            out[f"{clf}_{m}"] = run_analytic_fcl(cfg, fc, mode=m, label_space="shared",
                                                 classifier=clf)["FAA"]
        out[f"aligned_{m}"] = run_aligned_fcl(cfg, fc, mode=m)["FAA"]
    out["head_fed"] = run_aligned_fcl(cfg, fc, mode="fed", align=False)["FAA"]
    return out


def run_classifiers(bb, clients, data, seed, lr, n_tasks, rounds, batches, batch, head_lr, log=None):
    """Pool trained with exchange on the first task and frozen; then all classifiers
    on the original CLS features and on the prompt-adapted ones."""
    r1 = run_l2p(bb, clients, data, seed, "fed", lr, n_tasks, rounds, batches, batch,
                 train_tasks=1, return_clinics=True, log=log)
    cl = r1.pop("clinics")
    out = {"lr": lr, "head_lr": head_lr,
           "raw": classifiers_on(_feature_clients(clients, data), seed, n_tasks, head_lr,
                                 rounds, batches, batch)}
    for feat in ("cls", "concat"):
        out[feat] = classifiers_on(_adapted_clients(bb, cl, clients, data, feat), seed, n_tasks,
                                   head_lr, rounds, batches, batch)
    return out


SETUPS = {
    "specialties": {"kind": "specialties",
                    "clients": [(n, f) for n, f, *_ in FEDERATIONS["primary"]]},
    "path_n1000": {"kind": "single", "flag": "pathmnist", "n": 1000, "alpha": None},
    "path_n150_noniid": {"kind": "single", "flag": "pathmnist", "n": 150, "alpha": 0.3},
    "blood_n150_noniid": {"kind": "single", "flag": "bloodmnist", "n": 150, "alpha": 0.3},
}
DEFAULT_SETUPS = ["specialties", "path_n1000", "path_n150_noniid", "blood_n150_noniid"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--setups", nargs="+", default=DEFAULT_SETUPS, choices=list(SETUPS))
    ap.add_argument("--modes", nargs="+", default=["fed", "local"])
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.001])
    ap.add_argument("--feature", choices=["prompt", "cls"], default="prompt")
    ap.add_argument("--crypto", choices=["plaintext", "ckks"], default="plaintext")
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "l2p_real", "l2p_real.json"))
    ap.add_argument("--fresh", action="store_true", help="start from scratch instead of resuming")
    ap.add_argument("--hybrid", action="store_true",
                    help="pool trained on the first task, then method 2")
    ap.add_argument("--classifiers", action="store_true",
                    help="pool trained on the first task, then every classifier (one specialty)")
    ap.add_argument("--head-lr", type=float, default=0.03, help="learning rate of the gradient head")
    ap.add_argument("--aligned", action="store_true",
                    help="pool exchanged on every task + head alignment (one specialty)")
    ap.add_argument("--slow", type=float, nargs="+", default=[0.0, 0.1, 1.0],
                    help="pool learning-rate factor after the first task (--aligned)")
    args = ap.parse_args()
    if args.fresh and os.path.exists(args.out):
        os.remove(args.out)

    def log(s):
        print(s, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    bb = Backbone()
    flags = sorted({f for s in args.setups for f in
                    ([SETUPS[s]["flag"]] if SETUPS[s]["kind"] == "single"
                     else [f for _, f in SETUPS[s]["clients"]])})
    data = {}
    for f in flags:
        Itr, ytr, Ite, yte = load_images(f)
        Itr_g, Ite_g = torch.from_numpy(Itr).to(DEV), torch.from_numpy(Ite).to(DEV)
        data[f] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        log(f"[data] {f}: train {len(ytr)}, test {len(yte)}")
    # the images must be the ones behind the feature file, in the same order
    fp = os.path.join(ROOT, features_file("primary"))
    if os.path.exists(fp):
        ref = np.load(fp, allow_pickle=True)
        for name, f, *_ in FEDERATIONS["primary"]:
            if f in data:
                cos = (data[f][4].cpu().numpy() * ref[f"{name}_Xtr"]).sum(1)
                same = bool(np.array_equal(data[f][1], np.asarray(ref[f"{name}_ytr"]).ravel()))
                log(f"[check] {f}: min cosine to the feature file {cos.min():.5f}, "
                    f"labels equal: {same}")
                if cos.min() < 0.999 or not same:
                    raise SystemExit("the images do not match the feature file")

    for s in args.setups:
        for seed in args.seeds:
            clients = _index_clients(SETUPS[s], seed, args.tasks, data)
            key = f"{s}|analytic|seed={seed}"
            if key not in done:
                fc = _feature_clients(clients, data)
                ls = "disjoint" if SETUPS[s]["kind"] == "specialties" else "shared"
                cfg = ExperimentConfig(seed=seed, n_tasks=args.tasks, protocol="cil")
                done[key] = {m: {k: v for k, v in run_analytic_fcl(cfg, fc, mode=m, label_space=ls).items()
                                 if k in ("FAA", "Forgetting")} for m in ("local", "fed")}
            if args.aligned:
                if SETUPS[s]["kind"] != "single":
                    continue
                for lr in args.lrs:
                    for slow in args.slow:
                        key = f"{s}|aligned|slow={slow:g}|lr={lr}|seed={seed}"
                        if key in done:
                            continue
                        log(f"[aligned] {key}")
                        r = run_l2p_aligned(bb, clients, data, seed, lr, args.tasks, args.rounds,
                                            args.batches, args.batch, args.head_lr, slow, log=log)
                        log(f"    FAA {r['FAA']:.4f}  forgetting {r['Forgetting']:.4f}  ({r['seconds']:.0f} s)")
                        done[key] = r
                        with open(args.out, "w", encoding="utf-8") as f:
                            json.dump(done, f, indent=1, ensure_ascii=False)
                continue
            if args.classifiers:
                if SETUPS[s]["kind"] != "single":
                    continue
                for lr in args.lrs:
                    key = f"{s}|classifiers|lr={lr}|seed={seed}"
                    if key in done:
                        continue
                    log(f"[classifiers] {key}")
                    r = run_classifiers(bb, clients, data, seed, lr, args.tasks, args.rounds,
                                        args.batches, args.batch, args.head_lr)
                    for feat in ("raw", "cls", "concat"):
                        log(f"    {feat:6s} " + "  ".join(f"{k}={v:.4f}" for k, v in r[feat].items()))
                    done[key] = r
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(done, f, indent=1, ensure_ascii=False)
                continue
            if args.hybrid:
                for lr in args.lrs:
                    for pm in args.modes:
                        key = f"{s}|hybrid|{pm}|lr={lr}|seed={seed}"
                        if key in done:
                            continue
                        log(f"[hybrid] {key}")
                        r = run_hybrid(bb, clients, data, seed, lr, args.tasks, args.rounds,
                                       args.batches, args.batch, SETUPS[s]["kind"], pm)
                        log("    " + "  ".join(f"{k}={v['FAA']:.4f}" for k, v in r.items()
                                              if isinstance(v, dict)))
                        done[key] = r
                        with open(args.out, "w", encoding="utf-8") as f:
                            json.dump(done, f, indent=1, ensure_ascii=False)
                continue
            for lr in args.lrs:
                for mode in args.modes:
                    key = f"{s}|{mode}|lr={lr}|{args.feature}|{args.crypto}|seed={seed}"
                    if key in done:
                        continue
                    log(f"[run] {key}")
                    r = run_l2p(bb, clients, data, seed, mode, lr, args.tasks, args.rounds,
                                args.batches, args.batch, args.feature, args.crypto, log=log)
                    log(f"    FAA {r['FAA']:.4f}  forgetting {r['Forgetting']:.4f}  ({r['seconds']:.0f} s)")
                    done[key] = r
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(done, f, indent=1, ensure_ascii=False)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1, ensure_ascii=False)

    log("\n=== Summary (mean over seeds) ===")
    groups = {}
    for k, v in done.items():
        parts = k.split("|")
        if parts[1] == "hybrid":
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    groups.setdefault(f"{parts[0]:20s} hybrid (pool {parts[2]}, {parts[3]}): {kk}",
                                      []).append(vv["FAA"])
        elif parts[1] == "aligned":
            groups.setdefault(f"{parts[0]:20s} pool on all tasks + aligned head ({parts[2]}, {parts[3]})",
                              []).append(v["FAA"])
        elif parts[1] == "classifiers":
            for feat in ("raw", "cls", "concat"):
                for kk, vv in v[feat].items():
                    groups.setdefault(f"{parts[0]:20s} classifiers ({parts[2]}), {feat:6s} features: {kk}",
                                      []).append(vv)
        elif parts[1] == "analytic":
            for m in ("local", "fed"):
                groups.setdefault(f"{parts[0]:20s} method 2 on CLS features, {m}", []).append(v[m]["FAA"])
        else:
            name = f"{parts[0]:20s} L2P {parts[1]:5s} {parts[2]:9s} {parts[3]} {parts[4]}"
            groups.setdefault(name, []).append(v["FAA"])
    for k in sorted(groups):
        a = np.array(groups[k])
        log(f"  {k:70s} FAA {a.mean():.4f} ± {a.std():.4f}  ({len(a)} seeds)")


if __name__ == "__main__":
    main()
