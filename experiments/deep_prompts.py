#!/usr/bin/env python3
"""Method 1 with deep prompts: every task brings new images of all classes.

Scenario "new patients, same diagnoses" (data-incremental): the training data
of a clinic are split into tasks, each task holds images of every class. The
clinics train prompts and a cosine head by gradient steps and average them every
round through the same aggregator as method 1 (plaintext, CKKS or threshold CKKS).

  deep   one set of 5 tokens per transformer block of the frozen ViT-Tiny
         (VPT-deep, Jia et al., ECCV 2022): 11 520 values, the size of the L2P pool
  pool   the L2P pool, prompts selected by key and inserted at the input
  lora   baseline: low-rank adapters (LoRA, Hu et al., ICLR 2022; rank 4 on the qkv
         projection of every block) averaged by FedAvg
  full   baseline: FedAvg fine-tuning of the whole ViT-Tiny (5.5 million values)

Compared on the same splits with method 2 on frozen features (ridge and LDA from
the sums), a gradient head on frozen features, training without exchange (local)
and joint training on the pooled data of all clinics and tasks (joint, an upper
bound that is neither federated nor continual).

Hyper-parameters are not selected on the test split. A pilot run with a seed
that is never reported (--seeds 0 --lrs 0.001 0.003 0.01) is evaluated on
validation images; --pilot FILE then takes, for every size regime and mode, the
learning rate with the best mean validation accuracy over the MedMNIST datasets.
The independent datasets (Kather 2016, NLM malaria) are run with that rate and
take no part in the selection. Every clinic also gets its own validation images
(20 % of its size, its own class mix); their accuracy is stored with every run,
so that the choice between method 1 and method 2 can be made without the test split.

Requires torch, timm, medmnist and a GPU.

    python experiments/deep_prompts.py --seeds 0 --lrs 0.001 0.003 0.01 --out results/deep_prompts/pilot.json
    python experiments/deep_prompts.py --pilot results/deep_prompts/pilot.json --seeds 1 2 3 4 5
    python experiments/deep_prompts.py --pilot results/deep_prompts/pilot.json --seeds 1 \\
        --setups blood_n1000 --modes fed --crypto ckks
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # deterministic cuBLAS (see main)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from l2p_real import DEV, Backbone, _feature_clients, _index_clients, _rows, load_images, to_input  # noqa: E402

from core.align import run_aligned_fcl  # noqa: E402
from core.analytic import (  # noqa: E402
    SENSITIVITY_LDA,
    feature_map,
    lda_weights,
    pack,
    run_analytic_fcl,
    unpack,
)
from core.config import ExperimentConfig, TrainConfig  # noqa: E402
from core.crypto import Aggregator  # noqa: E402
from core.metrics import summarize  # noqa: E402
from core.profile import PROFILE, features_file  # noqa: E402

INDEPENDENT = ("kather2016", "malaria")
MEDMNIST = {"blood": "bloodmnist", "path": "pathmnist", "organ": "organamnist",
            "derma": "dermamnist", "tissue": "tissuemnist"}
SIZES = {"n1000": (1000, None), "n400": (400, None), "n150_noniid": (150, 0.3)}
SETUPS = {f"{short}_{size}": {"kind": "single", "flag": flag, "n": n, "alpha": alpha}
          for short, flag in {**MEDMNIST, "kather": "kather2016", "malaria": "malaria"}.items()
          for size, (n, alpha) in SIZES.items()}
DEFAULT_SETUPS = [f"{d}_{s}" for s in ("n1000", "n150_noniid") for d in MEDMNIST]
# third confirmation (--test-set fresh): MedMNIST datasets never used in this scenario, run with every setting
# frozen; not part of MEDMNIST, so the pilot and the default setups do not change
FRESH = {"oct": "octmnist", "pneumonia": "pneumoniamnist"}
for _short, _flag in FRESH.items():
    for _size, (_n, _alpha) in SIZES.items():
        SETUPS[f"{_short}_{_size}"] = {"kind": "single", "flag": _flag, "n": _n, "alpha": _alpha}
# two institutions (experiments/multicentre.py): two clinics per centre; "AB" - both centres
# federate, "A" / "B" - the clinics of one centre only (the test set always holds both centres)
MULTI = ("blood2c", "histo2c")
for _f in MULTI:
    for _size, (_n, _alpha) in SIZES.items():
        if _size == "n400":
            continue
        for _who in ("AB", "A", "B"):
            SETUPS[f"{_f}{_who}_{_size}"] = {"kind": "multi", "flag": _f, "n": _n, "alpha": _alpha,
                                             "centres": [0, 1] if _who == "AB" else [ord(_who) - 65]}
CENTRE_OF = {}       # flag -> (centre of every training, test and validation image)
# domain-incremental tasks: the same 11 organs on CT seen in three planes, one plane per task (axial -> coronal ->
# sagittal); every clinic gets n/3 images of each plane, the test images of task t are those of plane t
VIEWS = {"organviews": ("organamnist", "organcmnist", "organsmnist"),
         "organviewsrev": ("organsmnist", "organcmnist", "organamnist")}   # the same planes in reverse order
for _f in VIEWS:
    for _size, (_n, _alpha) in SIZES.items():
        SETUPS[f"{_f}_{_size}"] = {"kind": "views", "flag": _f, "n": _n, "alpha": _alpha}
VIEW_OF = {}         # flag -> (plane of every training, test and validation image)
# a shift between institutions as tasks: the same classes from one hospital per task (task 1 = the first centre of
# the order, task 2 = the second); every clinic gets n/2 images of each centre; tested on the test images of every
# centre seen so far. Built from the two-centre data of experiments/multicentre.py.
SITES = {"bloodsites": ("blood2c", (0, 1)), "bloodsitesrev": ("blood2c", (1, 0)),
         "histosites": ("histo2c", (0, 1)), "histositesrev": ("histo2c", (1, 0))}
for _f in SITES:
    for _size, (_n, _alpha) in SIZES.items():
        if _size != "n400":
            SETUPS[f"{_f}_{_size}"] = {"kind": "views", "flag": _f, "n": _n, "alpha": _alpha}
# fourth confirmation (--test-set fresh4): the coronal and sagittal CT datasets as new-patient datasets of their own
FRESH4 = {"organc": "organcmnist", "organs": "organsmnist"}
for _short, _flag in FRESH4.items():
    for _size, (_n, _alpha) in SIZES.items():
        SETUPS[f"{_short}_{_size}"] = {"kind": "single", "flag": _flag, "n": _n, "alpha": _alpha}
# --prompt-blocks k < 12: deep prompts only in the last k transformer blocks; the output of the first 12 - k frozen
# blocks is computed once per image and kept on the GPU (float16), so training runs through k blocks only.
# k = 12 (default) takes the original code path unchanged.
PROMPT_BLOCKS = 12
EARLY = {}           # (flag, split, k) -> tokens after block 12 - k, float16
# --train-tasks N: the iterative exchange (prompts, LoRA, ...) trains only in the first N tasks; later tasks add only
# the one-shot sums of method 2 on the (then fixed) features. None = every task (the original method).
TRAIN_TASKS = None
# "dev": the test images used during development (seeds 0-10); "confirm": other test images of the same
# official test split / test slides / test patients, never used before - the confirmatory evaluation;
# "confirm2": MedMNIST test images outside both (a fresh test after the confirmatory runs of profile v2
# had been seen); only for MedMNIST datasets with enough unused test images; "fresh": the datasets of FRESH,
# never used in this scenario (the usual pick of their test split)
TEST_SET = "dev"
N_TEST2 = 1600       # images of the "confirm2" test set (--n-test)
# test sets for which the reference variants of method 2 (method2_variants) are computed
VARIANT_SETS = ("confirm2", "fresh", "views_fresh", "sites_fresh", "sites_dev", "fresh4")


def _confirm_pick(n_all: int, n_dev: int, n_test: int, dev_pick=None) -> np.ndarray:
    """Positions of confirmatory test images: outside the development pick (rng(0).choice of n_dev)."""
    dev = dev_pick if dev_pick is not None else np.random.default_rng(0).choice(n_all, min(n_dev, n_all),
                                                                                 replace=False)
    rest = np.setdiff1d(np.arange(n_all), dev)
    return np.sort(np.random.default_rng(1).choice(rest, min(n_test, len(rest)), replace=False))


def _medmnist_confirm_test(flag: str, n_test: int = 800):
    """Confirmatory test images of a MedMNIST dataset (same preprocessing as load_images)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import medmnist_images as MI
    ds, n_all = MI.medmnist_split(flag, "test")
    idx = _confirm_pick(n_all, 800, n_test)
    return MI.images(flag, "test", idx, ds), ds.labels[idx].astype(np.int64).ravel()


def _confirm2_pick(n_all: int, n_test: int) -> np.ndarray:
    """Positions of the second confirmatory test set: outside the development pick and outside the
    first confirmatory pick (both of 800 images); fails when fewer than n_test images are left."""
    dev = np.random.default_rng(0).choice(n_all, min(800, n_all), replace=False)
    used = np.union1d(dev, _confirm_pick(n_all, 800, 800))
    rest = np.setdiff1d(np.arange(n_all), used)
    if len(rest) < n_test:
        raise SystemExit(f"confirm2: only {len(rest)} unused test images left, {n_test} wanted")
    return np.sort(np.random.default_rng(2).choice(rest, n_test, replace=False))


def _views_fresh_pick(n_all: int, n_test: int) -> np.ndarray:
    """Test positions for the confirmation of the CT-planes scenario: outside the development, first and second
    confirmatory picks of the same split (for the coronal and sagittal planes only the development pick was used)."""
    used = np.union1d(np.random.default_rng(0).choice(n_all, min(800, n_all), replace=False),
                      _confirm_pick(n_all, 800, 800))
    used = np.union1d(used, _confirm2_pick(n_all, 1600))
    rest = np.setdiff1d(np.arange(n_all), used)
    if len(rest) < n_test:
        raise SystemExit(f"views_fresh: only {len(rest)} unused test images left, {n_test} wanted")
    return np.sort(np.random.default_rng(3).choice(rest, n_test, replace=False))


def _fresh4_pick(n_all: int, n_test: int) -> np.ndarray:
    """Test positions of the fourth confirmation: outside every earlier pick of the same split (development,
    first and second confirmatory, CT-planes confirmation)."""
    used = np.union1d(np.random.default_rng(0).choice(n_all, min(800, n_all), replace=False),
                      _confirm_pick(n_all, 800, 800))
    used = np.union1d(used, _confirm2_pick(n_all, 1600))
    used = np.union1d(used, _views_fresh_pick(n_all, 800))
    rest = np.setdiff1d(np.arange(n_all), used)
    if len(rest) < n_test:
        raise SystemExit(f"fresh4: only {len(rest)} unused test images left, {n_test} wanted")
    return np.sort(np.random.default_rng(4).choice(rest, n_test, replace=False))


def _medmnist_confirm2_test(flag: str, n_test: int):
    """Second confirmatory test images of a MedMNIST dataset (same preprocessing as load_images)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import medmnist_images as MI
    ds, n_all = MI.medmnist_split(flag, "test")
    idx = _confirm2_pick(n_all, n_test)
    return MI.images(flag, "test", idx, ds), ds.labels[idx].astype(np.int64).ravel()


def regime(setup: str) -> str:
    return setup.split("_", 1)[1]


def load_independent(name: str, n_train: int, n_test: int, n_val: int):
    """Images of an independent dataset, split by slide or patient exactly as in
    scripts/prepare_independent.py. Validation images come from the training groups.
    Also returns the positions of the training images in the feature file."""
    from PIL import Image
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from prepare_independent import PRESETS, collect, split_by_group
    dirs, rx, _, limit = PRESETS[name]
    path = next((os.path.join(ROOT, "data", "independent", d) for d in dirs
                 if os.path.isdir(os.path.join(ROOT, "data", "independent", d))), None)
    if path is None:
        raise SystemExit(f"{name}: not found in data/independent (see scripts/prepare_independent.py)")
    rng = np.random.default_rng(0)
    paths, y, groups, _, _ = collect(path, rx, limit, rng)
    tr, te = split_by_group(y, groups, 0.2, rng)
    tr_idx, te_idx = np.nonzero(tr)[0], np.nonzero(te)[0]
    perm = np.random.default_rng(0).permutation(len(tr_idx))
    pick_tr, pick_val = perm[:n_train], perm[n_train:n_train + n_val]
    import multicentre
    if multicentre.VAL_BY_GROUP:                  # validation from other slides / patients than training
        g = np.asarray(groups)[tr_idx]
        a_, b_ = multicentre.group_val_split(np.arange(len(tr_idx)), g, n_train, n_val, np.random.default_rng(0),
                                             labels=np.asarray(y)[tr_idx])
        pick_tr, pick_val = a_[:n_train], b_[:n_val]
    pick_te = np.random.default_rng(0).choice(len(te_idx), min(n_test, len(te_idx)), replace=False)
    if TEST_SET == "confirm":
        pick_te = _confirm_pick(len(te_idx), n_test, n_test, dev_pick=pick_te)

    def images(ids):
        out = []
        for i in ids:
            with Image.open(paths[int(i)]) as im:
                out.append(np.asarray(im.convert("RGB").resize((224, 224), Image.BILINEAR)))
        return np.stack(out)

    return (images(tr_idx[pick_tr]), y[tr_idx[pick_tr]].astype(np.int64),
            images(te_idx[pick_te]), y[te_idx[pick_te]].astype(np.int64),
            images(tr_idx[pick_val]), y[tr_idx[pick_val]].astype(np.int64), pick_tr)


def load_split(flag: str, n_train: int = 3000, n_test: int = 800, n_val: int = 800):
    """(Itr, ytr, Ite, yte, Ival, yval, rows of Itr in the feature file or None)."""
    if TEST_SET == "confirm2" and (flag in INDEPENDENT or flag in MULTI):
        raise SystemExit(f"confirm2: no unused test images for {flag}")
    if TEST_SET == "fresh" and flag not in FRESH.values():
        raise SystemExit(f"fresh: {flag} was used in this scenario before")
    if TEST_SET != "fresh" and flag in FRESH.values():
        raise SystemExit(f"{flag} is reserved for --test-set fresh")
    if (TEST_SET == "fresh4") != (flag in FRESH4.values()):
        raise SystemExit(f"{flag}: --test-set fresh4 is only for {sorted(FRESH4.values())} and they only for it")
    if (TEST_SET in ("sites_fresh", "sites_dev")) != (flag in SITES):
        raise SystemExit(f"{flag}: --test-set sites_fresh / sites_dev go with the setups of SITES only")
    if flag in SITES:
        import multicentre
        base, order = SITES[flag]
        if TEST_SET == "sites_fresh":       # unused held-out images: after the development and confirmatory parts
            if base != "blood2c":
                raise SystemExit(f"{flag}: no unused test images (use --test-set sites_dev)")
            n_te, part = 400, 4             # positions 1600-2000 of the shuffled held-out images of every centre
        else:
            n_te, part = n_test, 0          # the development test images of the two-centre experiments
        *arrays, centres = multicentre.load(base, 2000, n_te, 400, test_part=part)
        VIEW_OF[flag] = tuple(np.where(c == order[0], 0, 1).astype(np.int16) for c in centres)
        return (*arrays, None)
    if flag in INDEPENDENT:
        return load_independent(flag, n_train, n_test, n_val)
    if flag in MULTI:
        import multicentre
        *arrays, centres = multicentre.load(flag, 2000, 800, 400, test_part=1 if TEST_SET == "confirm" else 0)
        CENTRE_OF[flag] = centres
        return (*arrays, None)
    if flag in VIEWS:
        if TEST_SET not in ("dev", "views_fresh"):
            raise SystemExit(f"{flag}: --test-set dev or views_fresh")
        parts = [list(load_images(f, n_train // len(VIEWS[flag]), n_test, n_val)) for f in VIEWS[flag]]
        if TEST_SET == "views_fresh":
            sys.path.insert(0, os.path.join(ROOT, "scripts"))
            import medmnist_images as MI
            for p_, f in zip(parts, VIEWS[flag]):
                ds, n_all = MI.medmnist_split(f, "test")
                idx = _views_fresh_pick(n_all, n_test)
                p_[2], p_[3] = MI.images(f, "test", idx, ds), ds.labels[idx].astype(np.int64).ravel()
        VIEW_OF[flag] = tuple(np.concatenate([np.full(len(p[k]), v, dtype=np.int16) for v, p in enumerate(parts)])
                              for k in (1, 3, 5))
        return (*(np.concatenate([p[k] for p in parts]) for k in range(6)), None)
    Itr, ytr, Ite, yte, Ival, yval = load_images(flag, n_train, n_test, n_val)
    if TEST_SET == "fresh4":
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import medmnist_images as MI
        ds, n_all = MI.medmnist_split(flag, "test")
        idx = _fresh4_pick(n_all, N_TEST2)
        Ite, yte = MI.images(flag, "test", idx, ds), ds.labels[idx].astype(np.int64).ravel()
    if TEST_SET == "confirm":
        Ite, yte = _medmnist_confirm_test(flag, n_test)
    elif TEST_SET == "confirm2":
        Ite, yte = _medmnist_confirm2_test(flag, N_TEST2)
    return Itr, ytr, Ite, yte, Ival, yval, None


def make_clients(setup: dict, seed: int, n_tasks: int, data):
    """Clinics of a setup (row indices into data[flag]); for two institutions, two clinics per
    centre built from the centre's own images. Returns (clients, centre of every clinic)."""
    if setup["kind"] == "views":
        return _view_clients(setup, seed, n_tasks, data), [0, 0, 0]
    if setup["kind"] != "multi":
        cl = _index_clients(setup, seed, n_tasks, data, incremental="data")
        return cl, [0] * len(cl)
    from core.analytic import build_single_specialty
    flag = setup["flag"]
    _, ytr, _, yte = data[flag][:4]
    c_tr = CENTRE_OF[flag][0]
    out, centres = [], []
    for c in setup["centres"]:
        idx = np.nonzero(c_tr == c)[0]
        cds = build_single_specialty(None, f"{flag}{c}", seed + 31 * c, 2, setup["n"], n_tasks, setup["alpha"],
                                     arrays=(idx[:, None], ytr[idx], np.arange(len(yte))[:, None], yte),
                                     incremental="data")
        out += [(cd, flag) for cd in cds]
        centres += [c] * len(cds)
    return out, centres


def _view_clients(setup: dict, seed: int, n_tasks: int, data, n_clinics: int = 3):
    """Three clinics; task t holds n/3 images of plane t of the clinic (Dirichlet class mix with alpha, the same mix
    in every plane) and is tested on all test images of plane t."""
    from core.data import ClientData, Task
    flag = setup["flag"]
    _, ytr, _, yte = data[flag][:4]
    v_tr, v_te, _ = VIEW_OF[flag]
    n_planes = len(VIEWS[flag]) if flag in VIEWS else len(SITES[flag][1])
    if n_tasks != n_planes:
        raise SystemExit(f"{flag}: one task per plane / centre, --tasks {n_planes}")
    rng = np.random.default_rng(seed)
    K = int(max(ytr.max(), yte.max())) + 1
    m = setup["n"] // n_tasks
    used = np.zeros(len(ytr), dtype=bool)
    out = []
    for i in range(n_clinics):
        share = (rng.dirichlet(setup["alpha"] * np.ones(K)) * 0.8 + 0.2 / K) if setup["alpha"] else None
        tasks = []
        for t in range(n_tasks):
            pool = (v_tr == t) & ~used
            if share is None:
                ch = rng.choice(np.nonzero(pool)[0], m, replace=False)
            else:
                ch = []
                for c in range(K):
                    cand = np.nonzero(pool & (ytr == c))[0]
                    ch.append(rng.choice(cand, min(len(cand), max(1, int(round(share[c] * m)))), replace=False))
                ch = np.concatenate(ch)
            used[ch] = True
            te = np.nonzero(v_te == t)[0]
            tasks.append(Task(task_id=t, X_train=ch[:, None].astype(np.float32), y_train=ytr[ch].astype(np.int64),
                              X_test=te[:, None].astype(np.float32), y_test=yte[te].astype(np.int64),
                              global_classes=list(range(K))))
        out.append((ClientData(client_id=i, name=f"{flag}_{i}", tasks=tasks, n_classes_total=K, n_classes_all=K), flag))
    return out


def with_val_training(clients, vrows, n_train: int, yval, seed: int):
    """The clinics with their validation images added to their training images, spread evenly over the
    tasks (rows n_train + i refer to validation image i; see the --train-on-val data below)."""
    rng = np.random.default_rng(20_000 + seed)
    out = []
    for (cd, flag), rows in zip(clients, vrows):
        c = copy.deepcopy(cd)
        for t, chunk in zip(c.tasks, np.array_split(rng.permutation(rows), len(c.tasks))):
            gc = np.asarray(t.global_classes)
            keep = np.isin(yval[chunk], gc)                 # a class the task does not hold stays out
            chunk = chunk[keep]
            t.X_train = np.concatenate([t.X_train, (n_train + chunk)[:, None].astype(t.X_train.dtype)])
            t.y_train = np.concatenate([t.y_train, np.searchsorted(gc, yval[chunk]).astype(t.y_train.dtype)])
        out.append((c, flag))
    return out


def val_rows(clients, yval, seed: int, share: float = 0.2, pools=None):
    """Validation images of every clinic: share of its size, its own class mix, no overlap.
    pools[i] (boolean over yval) restricts clinic i to the images of its own centre."""
    rng = np.random.default_rng(10_000 + seed)
    K = clients[0][0].n_classes_all
    free = np.ones(len(yval), dtype=bool)
    out = []
    for i, (cd, _) in enumerate(clients):
        own = pools[i] if pools is not None else True
        counts = np.zeros(K)
        for t in cd.tasks:
            counts += np.bincount(np.asarray(t.global_classes)[t.y_train], minlength=K)
        rows = []
        for c in range(K):
            cand = np.nonzero((yval == c) & free & own)[0]
            ch = rng.choice(cand, min(int(round(share * counts[c])), len(cand)), replace=False)
            free[ch] = False
            rows.append(ch)
        out.append(np.sort(np.concatenate(rows)))
    return out


class PromptClinic:
    """A clinic that trains prompts and a cosine head on images of all its classes.

    Both kinds of prompts hold 60 tokens of the backbone width (11 520 values for ViT-Tiny, 23 040 for
    ViT-Small), so the exchange costs the same.
    dp=(clip, noise multiplier, sampling rate) turns a step into DP-SGD: Poisson
    sampling, per-image gradients clipped to `clip`, Gaussian noise added to their sum.
    """

    def __init__(self, cd, images, queries, pcfg, kind, lr, seed, lam=0.5, n_tok=5, scale=10.0):
        g = torch.Generator().manual_seed(seed)
        self.cd, self.pcfg, self.kind, self.lam, self.scale = cd, pcfg, kind, lam, scale
        self.img, self.q = images, queries            # dicts: train / test / val
        self.late = kind == "deep" and PROMPT_BLOCKS < 12
        if kind == "deep":
            self.prompts = (torch.randn(PROMPT_BLOCKS, n_tok, pcfg.D, generator=g) * 0.02).to(DEV).requires_grad_()
            self.keys = None
        else:
            self.keys = (torch.randn(pcfg.M, pcfg.D_k, generator=g) * 0.02).to(DEV).requires_grad_()
            self.prompts = (torch.randn(pcfg.M, pcfg.L_p, pcfg.D, generator=g) * 0.02).to(DEV).requires_grad_()
        K = cd.n_classes_all
        self.W = torch.zeros(K, pcfg.D, device=DEV, requires_grad=True)
        self.b = torch.zeros(K, device=DEV, requires_grad=True)
        self.params = [p for p in (self.keys, self.prompts, self.W, self.b) if p is not None]
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.log_prior = None          # set per task when logit adjustment is on
        self.noise = torch.Generator(device=DEV).manual_seed(seed + 77)

    def cls(self, bb, u8, q):
        """CLS feature of the images and the key-matching loss (zero for deep prompts)."""
        if self.late:                       # u8 holds the cached tokens after block 12 - k here
            return forward_late(bb, u8, self.prompts), 0.0
        if self.kind == "deep":
            return bb.forward_deep(u8, self.prompts), 0.0
        sims = Fn.normalize(q, dim=1) @ Fn.normalize(self.keys, dim=1).T
        idx = sims.topk(self.pcfg.N, dim=1).indices
        c, _ = bb.forward(u8, self.prompts[idx].reshape(len(u8), -1, self.pcfg.D))
        return c, self.lam * (1.0 - sims.gather(1, idx)).mean()

    def train_step(self, bb, rows, y):
        with torch.autocast("cuda", enabled=(DEV == "cuda")):
            z, key_loss = self.cls(bb, self.img["train"][rows], self.q["train"][rows])
        lg = Fn.normalize(z.float(), dim=1) @ self.W.T * self.scale + self.b
        if self.log_prior is not None:
            lg = lg + self.log_prior
        loss = Fn.cross_entropy(lg, y) + key_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()

    def sample_grads(self, bb, u8, y):
        """Per-image gradients of the loss w.r.t. (prompts, W, b), flattened: [B, n_params].

        Every image gets its own copy of the parameters, so one backward pass
        gives exact per-image gradients (deep prompts only)."""
        if self.kind != "deep" or self.late:
            raise ValueError("per-image gradients are implemented for deep prompts in all 12 blocks")
        B = len(u8)
        P = self.prompts.detach().unsqueeze(0).repeat(B, 1, 1, 1).requires_grad_()
        W = self.W.detach().unsqueeze(0).repeat(B, 1, 1).requires_grad_()
        b = self.b.detach().unsqueeze(0).repeat(B, 1).requires_grad_()
        with torch.autocast("cuda", enabled=(DEV == "cuda")):
            z = bb.forward_deep(u8, P)
        lg = torch.einsum("bd,bkd->bk", Fn.normalize(z.float(), dim=1), W) * self.scale + b
        if self.log_prior is not None:
            lg = lg + self.log_prior
        gP, gW, gb = torch.autograd.grad(Fn.cross_entropy(lg, y, reduction="sum"), [P, W, b])
        return torch.cat([gP.reshape(B, -1), gW.reshape(B, -1), gb.reshape(B, -1)], dim=1).float()

    def dp_grad(self, bb, rows, y, clip, sigma, q, chunk=64):
        """Sum of clipped per-image gradients of a Poisson sample (rate q) plus Gaussian noise
        sigma * clip, and the expected batch size: the message of distributed DP (see dp_step)."""
        take = torch.rand(len(rows), device=DEV, generator=self.noise) < q
        rows, y = rows[take], y[take]
        total = torch.zeros(sum(p.numel() for p in self.params), device=DEV)
        for s in range(0, len(rows), chunk):
            g = self.sample_grads(bb, self.img["train"][rows[s:s + chunk]], y[s:s + chunk])
            total += (g * (clip / g.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)).sum(0)
        total += sigma * clip * torch.randn(total.shape, device=DEV, generator=self.noise)
        return total, q * len(take)

    def apply_grad(self, g):
        """One optimiser step with the given gradient vector."""
        self.opt.zero_grad(set_to_none=True)
        i = 0
        for p in self.params:
            p.grad = g[i:i + p.numel()].reshape(p.shape).clone()
            i += p.numel()
        self.opt.step()

    def dp_step(self, bb, rows, y, clip, sigma, q, chunk=64):
        """One DP-SGD step over the task rows: Poisson sampling at rate q."""
        take = torch.rand(len(rows), device=DEV, generator=self.noise) < q
        rows, y = rows[take], y[take]
        total = torch.zeros(sum(p.numel() for p in self.params), device=DEV)
        for s in range(0, len(rows), chunk):
            g = self.sample_grads(bb, self.img["train"][rows[s:s + chunk]], y[s:s + chunk])
            total += (g * (clip / g.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)).sum(0)
        total += sigma * clip * torch.randn(total.shape, device=DEV, generator=self.noise)
        total /= max(1.0, q * len(take))               # expected batch size
        self.opt.zero_grad(set_to_none=True)
        i = 0
        for p in self.params:
            p.grad = total[i:i + p.numel()].reshape(p.shape).clone()
            i += p.numel()
        self.opt.step()

    @torch.no_grad()
    def features(self, bb, rows, split="train", batch=256):
        out = []
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            with torch.autocast("cuda", enabled=(DEV == "cuda")):
                z, _ = self.cls(bb, self.img[split][r], self.q[split][r])
            out.append(Fn.normalize(z.float(), dim=1))
        return torch.cat(out) if out else torch.zeros(0, self.pcfg.D, device=DEV)

    def predict(self, F):
        return (F @ self.W.T * self.scale + self.b).argmax(1).cpu().numpy()

    def state(self):
        return torch.cat([p.detach().reshape(-1) for p in self.params]).double().cpu().numpy()

    def load(self, vec):
        i = 0
        with torch.no_grad():
            for p in self.params:
                p.copy_(torch.from_numpy(vec[i:i + p.numel()]).float().reshape(p.shape))
                i += p.numel()


class LoRALinear(torch.nn.Module):
    """A frozen linear layer plus a trainable low-rank update B A (B starts at zero)."""

    def __init__(self, base, rank, gen, alpha=8.0):
        super().__init__()
        self.base, self.gain = base, alpha / rank
        self.A = torch.nn.Parameter(torch.randn(rank, base.in_features, generator=gen) * 0.02)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype) * self.gain


class TunedClinic(PromptClinic):
    """Baselines that change the network itself: every clinic has its own copy of ViT-Tiny
    and trains all of it (full) or low-rank adapters (lora) together with the cosine head."""

    def __init__(self, bb, cd, images, queries, pcfg, kind, lr, seed, rank=4, scale=10.0):
        import copy
        g = torch.Generator().manual_seed(seed)
        self.cd, self.pcfg, self.kind, self.scale = cd, pcfg, kind, scale
        self.img, self.q = images, queries
        self.m = copy.deepcopy(bb.m)
        if kind == "lora":
            for blk in self.m.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, g)
            self.m.to(DEV)
            body = [p for n, p in self.m.named_parameters() if n.endswith((".A", ".B"))]
        elif kind == "lorabig":        # a stronger LoRA (post hoc, review 8): rank 16 on every linear layer of a block
            for blk in self.m.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, 16, g)
                blk.attn.proj = LoRALinear(blk.attn.proj, 16, g)
                blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, 16, g)
                blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, 16, g)
            self.m.to(DEV)
            body = [p for n, p in self.m.named_parameters() if n.endswith((".A", ".B"))]
        else:
            body = list(self.m.parameters())
        for p in self.m.parameters():
            p.requires_grad = False
        for p in body:
            p.requires_grad = True
        K = cd.n_classes_all
        self.W = torch.zeros(K, pcfg.D, device=DEV, requires_grad=True)
        self.b = torch.zeros(K, device=DEV, requires_grad=True)
        self.params = body + [self.W, self.b]
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.log_prior = None

    def cls(self, bb, u8, q):
        return self.m(to_input(u8)), 0.0


@torch.no_grad()
def early_tokens(bb, u8_all, s: int, batch: int = 128):
    """Tokens after the first s frozen blocks (no prompts), float16."""
    out = []
    for i in range(0, len(u8_all), batch):
        with torch.autocast("cuda", enabled=(DEV == "cuda")):
            x = bb.m.norm_pre(bb.tokens(u8_all[i:i + batch]))
            for blk in bb.m.blocks[:s]:
                x = blk(x)
        out.append(x.half())
    return torch.cat(out)


def forward_late(bb, xs, prompts):
    """CLS after blocks 12 - k .. 11 with deep prompts [k, p, D] inserted before each of them."""
    s, p = 12 - prompts.shape[0], prompts.shape[-2]
    x = xs
    for j, blk in enumerate(bb.m.blocks[s:]):
        pr = prompts[j].to(x.dtype).expand(len(x), -1, -1)
        x = blk(torch.cat([x[:, :1], pr, x[:, 1:] if j == 0 else x[:, 1 + p:]], dim=1))
    return bb.m.norm(x)[:, 0]


def _clinic(bb, cd, flag, data, val, pcfg, kind, lr, seed, n_tok=5):
    Itr, _, Ite, _, Qtr, Qte = data[flag]
    Ival, Qval = val[flag][0], val[flag][2]
    images = {"train": Itr, "test": Ite, "val": Ival}
    if kind == "deep" and PROMPT_BLOCKS < 12:
        for k_ in [k_ for k_ in EARLY if k_[0] != flag or k_[2] != PROMPT_BLOCKS]:
            del EARLY[k_]                    # only the running dataset stays on the GPU
        for split, u8 in list(images.items()):
            if (flag, split, PROMPT_BLOCKS) not in EARLY:
                EARLY[(flag, split, PROMPT_BLOCKS)] = early_tokens(bb, u8.to(DEV), 12 - PROMPT_BLOCKS)
            images[split] = EARLY[(flag, split, PROMPT_BLOCKS)]
    queries = {"train": Qtr, "test": Qte, "val": Qval}
    if kind in ("full", "lora", "lorabig"):
        c = TunedClinic(bb, cd, images, queries, pcfg, kind, lr, seed)
    else:
        c = PromptClinic(cd, images, queries, pcfg, kind, lr, seed, n_tok=n_tok)
    c.yval = val[flag][1]
    return c


def cd_task(cd, t):
    """Rows and labels (global class indices) of the training images of task t."""
    tk = cd.tasks[t]
    return _rows(tk.X_train), torch.tensor(tk.global_classes, device=DEV)[torch.from_numpy(tk.y_train).to(DEV)]


def _task_data(c, t):
    return cd_task(c.cd, t)


class GpuMeter:
    """Energy (NVML counter, J) and wall time of the code between start() and stop(),
    accumulated over calls. Energy is None when NVML is not available."""

    def __init__(self):
        self.joules, self.seconds, self._h = 0.0, 0.0, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:                                   # noqa: BLE001
            self._nv = None

    def _mj(self):
        return self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h) if self._h is not None else 0

    def start(self):
        if DEV == "cuda":
            torch.cuda.synchronize()
        self._t, self._e = time.perf_counter(), self._mj()

    def stop(self):
        if DEV == "cuda":
            torch.cuda.synchronize()
        self.seconds += time.perf_counter() - self._t
        self.joules += (self._mj() - self._e) / 1000.0

    def summary(self):
        return {"train_seconds": self.seconds, "train_gpu_joules": self.joules if self._h is not None else None}


def _make_aggregator(cfg, crypto, n):
    if crypto == "threshold":                    # no whole key anywhere; signed updates
        from core.mhe import ThresholdAggregator
        return ThresholdAggregator(n, sign=True)
    return Aggregator(cfg, mode=crypto)


def run_prompt_stream(bb, clients, data, val, vrows, seed, mode, kind, lr, n_tasks, rounds, batches,
                      batch, crypto="plaintext", log=None, adjust=None, local_epochs=0.0, dp=None,
                      hook=None, init=None, keep_state=False, dump=None, n_tok=5, dp_sums=None):
    """Prompts and head trained task after task when every task holds all classes.

    mode fed: prompts and head are averaged every round; local: no exchange.
    Besides the trained head, LDA is evaluated on sums of the prompt features
    accumulated over tasks (each task with the prompts of its time); with exchange
    the clinics share one feature space, so the sums are added over clinics.

    adjust        "local": the log of the clinic's own class shares is added to the logits
                  during training (logit adjustment for label skew, Zhang et al., ICML 2022);
                  "relative": log(own share) - log(share over all clinics); the common
                  shares need the sum of the class counts of the task (K numbers).
    local_epochs  if > 0, a clinic makes this many passes over its task data per round
                  instead of a fixed number of batches.
    dp            (clip, noise multiplier[, "local" | "dist"]): DP-SGD with Poisson sampling at
                  rate batch / (images of the clinic in the task). "local" (default): every
                  clinic makes its own noisy steps and the parameter updates are averaged every
                  round. "dist" (distributed DP, valid only with encryption): every step, each
                  clinic sends the sum of its clipped gradients with noise
                  sigma / sqrt(n - 1) through the aggregator, and all clinics make the same
                  optimiser step with the total; a participant, who can remove its own noise,
                  still faces noise sigma in the sum of the others, and so does the model.
                  The sums of method 2 are then not exchanged (they would need noise of their
                  own), so only the trained head is evaluated.
    init          "lda": before the first task the head is set to the LDA solution of
                  method 2 on the frozen features of that task (one exchange of the sums;
                  with mode local the clinic uses its own sums). "dpproto" (with dp, whose
                  fourth element is {"z_center", "z_proto"}): the head is set to centred
                  prototypes of method 2 released under DP (two noisy sums, see the code).
    hook          called as hook(t, r, clinics, before, after) after every round with the
                  parameter vectors before local training and after it (before averaging).
    dump          a dict that receives, after the last task, the scores of the head and of
                  LDA on the prompt features for every test and validation image (see _scores).
    dp_sums       with dp: noise multiplier z of the one-shot sums, which are then exchanged under DP too
                  (the hybrid under DP): every task, each clinic sends the sums of its unit-norm prompt
                  features and, separately, of its unit-norm frozen features (G, C and class counts, L2
                  sensitivity sqrt 3) with Gaussian noise z * sqrt 3 / sqrt(n - 1) (distributed noise, as
                  the DP-SGD steps); LDA gets a ridge of 2 sigma sqrt(d). The dump then also holds LDA from the
                  frozen sums (test_ldaf). None (default): unchanged behaviour.
    """
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cl = [_clinic(bb, cd, flag, data, val, cfg.pool, kind, lr, seed + 100, n_tok) for cd, flag in clients]
    if mode == "fed":
        for c in cl[1:]:
            c.load(cl[0].state())
    agg = _make_aggregator(cfg, crypto, len(cl))
    # the sums of method 2 on the prompt features go through an aggregator of their own
    agg_sums = _make_aggregator(cfg, crypto, len(cl))
    K, d = cl[0].cd.n_classes_all, cfg.pool.D
    sums = [[np.zeros((d, d)), np.zeros((d, K)), np.zeros(K)] for _ in cl]
    sums_f = [[np.zeros((d, d)), np.zeros((d, K)), np.zeros(K)] for _ in cl]     # frozen features (dp_sums)
    with_sums = not dp or dp_sums is not None
    own_noisy_f = [None]          # every clinic's noisy share of the frozen sums, summed over tasks (dump only)
    s_ridge = 0.0
    if dp_sums is not None:
        if mode != "fed" or len(cl) < 3:
            raise ValueError("dp_sums: distributed noise needs the exchange and at least 3 clinics")
        s_ridge = 2.0 * dp_sums * SENSITIVITY_LDA * np.sqrt(d)    # noise of the others' sum, seen by a participant
        g_dp = np.random.default_rng(seed * 1000 + 717)
    R, R_lda = np.zeros((n_tasks, n_tasks)), np.zeros((n_tasks, n_tasks))
    if adjust == "relative" and mode != "fed":
        raise ValueError("relative logit adjustment needs the exchange (mode fed)")
    t0 = time.time()
    meter = GpuMeter()
    if init == "lda":
        st = []
        for c in cl:
            rows, y = _task_data(c, 0)
            F = c.q["train"][rows].double().cpu().numpy()
            Y = np.zeros((len(F), K))
            Y[np.arange(len(F)), y.cpu().numpy()] = 1.0
            st.append((F.T @ F, F.T @ Y, Y.sum(0)))
        for i, c in enumerate(cl):
            W, bias = lda_weights(*(sum(x[j] for x in st) if mode == "fed" else st[i][j] for j in range(3)))
            with torch.no_grad():
                c.W.copy_(torch.from_numpy(W.T / c.scale).float())
                c.b.copy_(torch.from_numpy(np.maximum(bias, -30.0)).float())
    if init == "dpproto":
        # head from method 2 under DP: noisy mean of the normalised frozen task-1 features (sum + count,
        # noise multiplier z_center, sensitivity sqrt 2), then noisy class sums of the centred features
        # (z_proto, sensitivity 1); the head scores (f - mu) . m_k / |m_k|. Distributed noise with "dist".
        # The privacy cost is accounted for by the caller together with the DP-SGD steps.
        zc, zp = dp[3]["z_center"], dp[3]["z_proto"]
        div = np.sqrt(len(cl) - 1) if (mode == "fed" and len(dp) > 2 and dp[2] == "dist" and len(cl) > 2) else 1.0
        g = np.random.default_rng(seed * 1000 + 313)
        F0 = []
        for c in cl:
            rows, y = _task_data(c, 0)
            F0.append((c.q["train"][rows].double().cpu().numpy(), y.cpu().numpy()))
        parts = [np.concatenate([F.sum(0), [len(F)]]) + g.normal(0.0, zc * np.sqrt(2.0) / div, d + 1) for F, _ in F0]
        tots = [agg.aggregate(parts) * len(cl)] * len(cl) if mode == "fed" else parts
        mus = [tt[:d] / max(1.0, tt[d]) for tt in tots]
        parts = []
        for (F, y), mu in zip(F0, mus):
            Fc = F - mu
            Fc = Fc / np.maximum(np.linalg.norm(Fc, axis=1, keepdims=True), 1e-12)
            parts.append((Fc.T @ np.eye(K)[y]).reshape(-1) + g.normal(0.0, zp / div, d * K))
        Cs = [agg.aggregate(parts) * len(cl)] * len(cl) if mode == "fed" else parts
        for c, Cv, mu in zip(cl, Cs, mus):
            M = Cv.reshape(d, K)
            M = M / np.maximum(np.linalg.norm(M, axis=0, keepdims=True), 1e-12)
            with torch.no_grad():
                c.W.copy_(torch.from_numpy(M.T.copy()).float())
                c.b.copy_(torch.from_numpy(-c.scale * (mu @ M)).float())
    for t in range(n_tasks):
        prep = []
        for c in cl:
            rows, y = _task_data(c, t)
            nb = batches if local_epochs <= 0 else max(1, round(local_epochs * len(rows) / batch))
            prep.append((rows, y, nb if len(rows) else 0))
        total = sum(torch.bincount(y, minlength=K).double() for _, y, _ in prep)
        for c, (rows, y, _) in zip(cl, prep):
            if adjust and len(rows):
                share = torch.bincount(y, minlength=K).double() / len(rows)
                c.log_prior = torch.log(share.clamp_min(1e-8))
                if adjust == "relative":
                    c.log_prior = c.log_prior - torch.log((total / total.sum()).clamp_min(1e-8))
                c.log_prior = c.log_prior.float()
        dist = bool(dp) and len(dp) > 2 and dp[2] == "dist"
        for r in range(rounds if TRAIN_TASKS is None or t < TRAIN_TASKS else 0):
            before = [c.state() for c in cl]
            meter.start()
            if dist:                                  # distributed DP: one aggregated noisy gradient per step
                nb = max(p_[2] for p_ in prep)
                sent = [torch.zeros(before[0].size, device=DEV) for _ in cl]
                for k in range(nb):
                    lr_k = 0.5 * lr * (1 + np.cos(np.pi * (r * nb + k) / (rounds * nb)))
                    msgs, n_exp = [], 0.0
                    for c, (rows, y, _) in zip(cl, prep):
                        g, e = c.dp_grad(bb, rows, y, dp[0], dp[1] / np.sqrt(max(1, len(cl) - 1)),
                                         min(1.0, batch / max(1, len(rows))))
                        msgs.append(g)
                        n_exp += e
                    tot = torch.from_numpy(np.asarray(agg.aggregate([m.double().cpu().numpy() for m in msgs]))
                                           * len(cl)).float().to(DEV)
                    for i, c in enumerate(cl):
                        for gr in c.opt.param_groups:
                            gr["lr"] = lr_k
                        c.apply_grad(tot / max(1.0, n_exp))
                        sent[i] -= msgs[i]
                meter.stop()
                if hook:                              # what each clinic sent, as a descent direction
                    hook(t, r, cl, before, [b + s.cpu().numpy() for b, s in zip(before, sent)])
                continue
            for c, (rows, y, nb) in zip(cl, prep):
                for k in range(nb):
                    for gr in c.opt.param_groups:          # cosine decay within the task
                        gr["lr"] = 0.5 * lr * (1 + np.cos(np.pi * (r * nb + k) / (rounds * nb)))
                    if dp:
                        c.dp_step(bb, rows, y, dp[0], dp[1], min(1.0, batch / len(rows)))
                    else:
                        pick = torch.from_numpy(rng.choice(len(rows), min(batch, len(rows)),
                                                           replace=False)).to(DEV)
                        c.train_step(bb, rows[pick], y[pick])
            meter.stop()
            if hook:
                hook(t, r, cl, before, [c.state() for c in cl])
            if mode == "fed":
                avg = agg.aggregate([c.state() - b for c, b in zip(cl, before)])
                for c, b in zip(cl, before):
                    c.load(b + avg)
        new, new_f = [], []
        for c, (rows, y, _) in zip(cl, prep) if with_sums else ():
            F = c.features(bb, rows).double().cpu().numpy()
            if dp_sums is not None:
                F = feature_map(F)                 # unit norm bounds the sensitivity
                Ff = feature_map(c.q["train"][rows].double().cpu().numpy())
            Y = np.zeros((len(F), K))
            Y[np.arange(len(F)), y.cpu().numpy()] = 1.0
            new.append((F.T @ F, F.T @ Y, Y.sum(0)))
            if dp_sums is not None:
                new_f.append((Ff.T @ Ff, Ff.T @ Y, Y.sum(0)))

        def exchange(stats, keep=None):
            vecs = [np.concatenate([pack(G, C), N]) for G, C, N in stats]
            if dp_sums is not None:
                sd = dp_sums * SENSITIVITY_LDA / np.sqrt(len(cl) - 1)
                vecs = [v + g_dp.normal(0.0, sd, v.shape) for v in vecs]
                if keep is not None:
                    keep[0] = vecs if keep[0] is None else [a + b for a, b in zip(keep[0], vecs)]
            tot = agg_sums.aggregate(vecs) * len(cl)
            G, C = unpack(tot[:-K], d, K)
            return [(G, C, tot[-K:])] * len(cl)
        if mode == "fed" and with_sums:         # one exchange of the sums per task, as in method 2
            new = exchange(new)
            if dp_sums is not None:
                new_f = exchange(new_f, keep=own_noisy_f)
        for i in range(len(cl) if with_sums else 0):
            for j in range(3):
                sums[i][j] += new[i][j]
                if dp_sums is not None:
                    sums_f[i][j] += new_f[i][j]
        for j in range(t + 1):
            acc, acc_lda = [], []
            for i, c in enumerate(cl):
                tk = c.cd.tasks[j]
                y = np.asarray(tk.global_classes)[tk.y_test]
                F = c.features(bb, _rows(tk.X_test), "test")
                acc.append(float((c.predict(F) == y).mean()))
                if with_sums:
                    W, bias = lda_weights(*sums[i], ridge=s_ridge)
                    Fn_ = F.double().cpu().numpy()
                    if dp_sums is not None:
                        Fn_ = feature_map(Fn_)
                    acc_lda.append(float(((Fn_ @ W + bias).argmax(1) == y).mean()))
            R[t, j], R_lda[t, j] = float(np.mean(acc)), float(np.mean(acc_lda)) if acc_lda else 0.0
        if log:
            log(f"    task {t}: head {R[t, :t + 1].mean():.3f}  lda {R_lda[t, :t + 1].mean():.3f}")
    res = summarize(R)
    res.update({"FAA_lda": summarize(R_lda)["FAA"],
                "acc_after_task": [float(R[t, :t + 1].mean()) for t in range(n_tasks)],
                "lda_after_task": [float(R_lda[t, :t + 1].mean()) for t in range(n_tasks)],
                "mode": mode, "kind": kind, "lr": lr, "seed": seed,
                "floats_per_exchange": int(cl[0].state().size),
                "logit_adjust": adjust or "none", "local_epochs": float(local_epochs), "init": init or "zero",
                "exchanges_per_task": (rounds if TRAIN_TASKS is None else rounds * min(n_tasks, TRAIN_TASKS) / n_tasks)
                if mode == "fed" else 0,
                "seconds": time.time() - t0, "backend": agg.backend_name()})
    res.update(meter.summary())
    res.update(_validate(bb, cl, vrows, val, None if dp else sums))
    if dump is not None and dp_sums is not None and own_noisy_f[0] is not None:
        dump["dp_own_noisy_frozen_sums"] = np.stack(own_noisy_f[0]).astype(np.float32)
    if dump is not None and with_sums:
        dump.update(_scores(bb, cl, vrows, sums, sums_f if dp_sums is not None else None, s_ridge,
                            1e-2 + s_ridge * np.sqrt(n_tasks)))
    if dp:
        if not with_sums:
            res.pop("FAA_lda")
            res.pop("lda_after_task")
        res["dp"] = {"clip": dp[0], "noise_multiplier": dp[1]}
        if dp_sums is not None:
            res["dp"]["sums_noise_multiplier"] = dp_sums
    if keep_state:
        res["_state"] = cl[0].state()
    if mode == "fed":
        res["comm"] = agg.stats.summary()
        res["comm_sums"] = agg_sums.stats.summary()
        res["sums_floats"] = int(pack(np.zeros((d, d)), np.zeros((d, K))).size + K)
    if crypto in ("ckks", "threshold") and agg.real_ckks:
        res["drift"] = agg.drift_summary()
        res["drift_sums"] = agg_sums.drift_summary()
        res["server_has_secret_key"] = agg.server_has_secret_key() or agg_sums.server_has_secret_key()
    if crypto == "threshold":
        res["scheme"] = agg.scheme()
        res["signed_rounds_verified"] = agg.verified + agg_sums.verified
        agg.close()
        agg_sums.close()
    return res


def _bits(ok) -> str:
    """Per-image correctness as a string of 0 and 1 (clinic after clinic, rows in order)."""
    return "".join("1" if x else "0" for x in np.concatenate(ok)) if ok else ""


def _validate(bb, cl, vrows, val, sums=None):
    """Accuracy on the validation images of the clinics (pooled over clinics) and the
    correctness of every image, which lets two classifiers be compared image by image."""
    ok, ok_lda = [], []
    for i, c in enumerate(cl):
        if len(cl) == 1:                         # joint model: validation images of all clinics
            rows = np.concatenate(vrows)
        else:
            rows = vrows[i]
        F = c.features(bb, torch.from_numpy(rows).to(DEV), "val")
        y = c.yval[rows]
        ok.append(c.predict(F) == y)
        if sums is not None:
            W, bias = lda_weights(*sums[i])
            ok_lda.append((F.double().cpu().numpy() @ W + bias).argmax(1) == y)
    n = sum(len(x) for x in ok)
    out = {"val_acc": float(np.concatenate(ok).mean()) if n else 0.0, "val_n": n, "val_ok": _bits(ok)}
    if sums is not None:
        out["val_acc_lda"] = float(np.concatenate(ok_lda).mean()) if n else 0.0
        out["val_ok_lda"] = _bits(ok_lda)
    return out


@torch.no_grad()
def _scores(bb, cl, vrows, sums, sums_f=None, ridge=0.0, ridge_reg=1e-2):
    """Scores of the trained head (logits) and of LDA on the prompt features (discriminants)
    for every test image of every clinic and task and every validation image of the clinic.
    Arrays: test_* over (clinic, task, row), val_* over (clinic, row). With sums_f (the hybrid under DP):
    features are unit-normalised as in the noisy sums, and LDA and ridge regression from the frozen sums are added
    (*_ldaf, *_ridgef; ridge_reg = lambda of the ridge, which grows with the noise as in core.analytic)."""
    keys = ["test_y", "test_clinic", "test_task", "test_row", "test_head", "test_ldap",
            "val_y", "val_clinic", "val_row", "val_head", "val_ldap"]
    if sums_f is not None:
        keys += ["test_ldaf", "val_ldaf", "test_ridgef", "val_ridgef"]
    out = {k: [] for k in keys}
    for i, c in enumerate(cl):
        W, bias = lda_weights(*sums[i], ridge=ridge)
        if sums_f is not None:
            Wf, bf = lda_weights(*sums_f[i], ridge=ridge)
            Wr = np.linalg.solve(sums_f[i][0] + ridge_reg * np.eye(len(sums_f[i][0])), sums_f[i][1])
        parts = [("test", j, _rows(tk.X_test), np.asarray(tk.global_classes)[tk.y_test])
                 for j, tk in enumerate(c.cd.tasks)]
        parts.append(("val", -1, torch.from_numpy(vrows[i]).to(DEV), c.yval[vrows[i]]))
        for split, j, rows, y in parts:
            F = c.features(bb, rows, split)
            head = (F @ c.W.T * c.scale + c.b).float().cpu().numpy()
            Fd = F.double().cpu().numpy()
            if sums_f is not None:
                Fd = feature_map(Fd)
                Q = feature_map(c.q[split][rows].double().cpu().numpy())
                out[f"{split}_ldaf"].append((Q @ Wf + bf).astype(np.float32))
                out[f"{split}_ridgef"].append((Q @ Wr).astype(np.float32))
            ldap = Fd @ W + bias
            out[f"{split}_y"].append(np.asarray(y, dtype=np.int16))
            out[f"{split}_clinic"].append(np.full(len(y), i, dtype=np.int16))
            out[f"{split}_row"].append(rows.cpu().numpy().astype(np.int32))
            out[f"{split}_head"].append(head.astype(np.float32))
            out[f"{split}_ldap"].append(ldap.astype(np.float32))
            if split == "test":
                out["test_task"].append(np.full(len(y), j, dtype=np.int16))
    return {k: np.concatenate(v) for k, v in out.items()}


def encrypted_rule(dump, crypto, n_clinics, seed):
    """The hybrid rule (experiments/hybrid_rules.py, CHOSEN) run as the clinics run it: its validation
    sums go through the same kind of aggregator as the other exchanges."""
    import hybrid_rules as H
    agg = _make_aggregator(ExperimentConfig(seed=seed), crypto, n_clinics)
    try:
        res = H.rule_with_sums(dump, lambda vs: np.asarray(agg.aggregate([np.asarray(v, np.float64) for v in vs]))
                               * len(vs))
    finally:
        if hasattr(agg, "close"):
            agg.close()
    plain = H.rule_with_sums(dump, lambda vs: np.sum(vs, axis=0))
    return {"rule": H.CHOSEN, "FAA": H.faa(res["pred"], dump), "w": res["w"], "m2": res["m2"],
            "temps": res["temps"], "same_as_plaintext_sums": bool((res["pred"] == plain["pred"]).all()),
            "backend": agg.backend_name() if hasattr(agg, "backend_name") else crypto}


def frozen_scores(fc, Qval, vrows, Ws):
    """Scores of the classifiers of method 2 on the frozen features (ridge: F W; LDA: F W + b)
    for the same test and validation images as _scores. Ws: {"ridge": [W per clinic], "lda": [...]}."""
    out = {}
    for name, Wl in Ws.items():
        te, va = [], []
        for i, (cd, W) in enumerate(zip(fc, Wl)):
            Wm, b = (W[:-1], W[-1]) if name.startswith("lda") else (W, 0.0)
            for tk in cd.tasks:
                te.append((feature_map(tk.X_test) @ Wm + b).astype(np.float32))
            va.append((feature_map(Qval[vrows[i]]) @ Wm + b).astype(np.float32))
        out[f"test_{name}"], out[f"val_{name}"] = np.concatenate(te), np.concatenate(va)
    return out


def run_prompt_joint(bb, clients, data, val, vrows, seed, kind, lr, n_tasks, steps, batch, log=None, n_tok=5):
    """Upper bound: one model trained on the pooled data of all clinics and tasks."""
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cl = [_clinic(bb, cd, flag, data, val, cfg.pool, kind, lr, seed + 100, n_tok) for cd, flag in clients]
    c = cl[0]
    parts = [_task_data(x, t) for x in cl for t in range(n_tasks)]
    rows, y = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    t0 = time.time()
    for k in range(steps):
        for gr in c.opt.param_groups:
            gr["lr"] = 0.5 * lr * (1 + np.cos(np.pi * k / steps))
        pick = torch.from_numpy(rng.choice(len(rows), min(batch, len(rows)), replace=False)).to(DEV)
        c.train_step(bb, rows[pick], y[pick])
    acc = []
    for x in cl:
        for tk in x.cd.tasks:
            yt = np.asarray(tk.global_classes)[tk.y_test]
            acc.append(float((c.predict(c.features(bb, _rows(tk.X_test), "test")) == yt).mean()))
    res = {"FAA": float(np.mean(acc)), "mode": "joint", "kind": kind, "lr": lr, "seed": seed,
           "steps": steps, "seconds": time.time() - t0}
    res.update(_validate(bb, [c], vrows, val))
    if log:
        log(f"    joint: {res['FAA']:.4f}")
    return res


def centre_lda_weights(ccfg, fc, centres):
    """LDA of every clinic from the sums of the clinics of its own institution only ("ldac", used by
    the rule mix-r2 with clinics of several institutions); a separate encrypted exchange per institution.
    None when all clinics belong to one institution."""
    if centres is None or len(set(centres)) < 2:
        return None
    W = [None] * len(fc)
    for c in sorted(set(centres)):
        idx = [i for i, ci in enumerate(centres) if ci == c]
        r = run_analytic_fcl(ccfg, [fc[i] for i in idx], mode="fed", label_space="shared", classifier="lda")
        for i, w in zip(idx, r["W_final"]):
            W[i] = w
    return W


LAM_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)        # ridge lambda, chosen on the validation images
SHRINK_GRID = (0.01, 0.03, 0.1, 0.3, 0.6)        # LDA covariance shrinkage, chosen on the validation images


def _with_validation(fc, Qval, yval, vrows):
    """The same clinics with their validation images added to the training images of the first task
    (method 2 depends only on the summed statistics, so where they are added does not matter)."""
    out = []
    for cd, rows in zip(fc, vrows):
        c = copy.deepcopy(cd)
        t = c.tasks[0]
        local = np.searchsorted(np.asarray(t.global_classes), yval[rows])
        t.X_train = np.concatenate([t.X_train, Qval[rows].astype(t.X_train.dtype)])
        t.y_train = np.concatenate([t.y_train, local.astype(t.y_train.dtype)])
        out.append(c)
    return out


def method2_variants(ccfg, fc, Qval, yval, vrows, val_ok):
    """Fairer references for method 2 (added after the review of the v2 confirmatory runs): ridge
    lambda / LDA shrinkage chosen by the summed validation accuracy of the clinics (counts of correct
    answers, a sum through the aggregator), and ridge / LDA on training + validation images with the
    preset settings. Returns ({name: FAA}, {name: weights per clinic}, {name: chosen value})."""
    faa, Ws, chosen = {}, {}, {}
    for clf, grid, kw in (("ridge", LAM_GRID, "lam"), ("lda", SHRINK_GRID, "lda_shrink")):
        best = None
        for v in grid:
            r = run_analytic_fcl(ccfg, fc, mode="fed", label_space="shared", classifier=clf, **{kw: v})
            n_ok = int(sum(o.sum() for o in val_ok(r["W_final"], clf == "lda")))
            if best is None or n_ok > best[0]:          # ties: the first (smallest) value
                best = (n_ok, v, r)
        faa[f"{clf}_fed_tuned"] = best[2]["FAA"]
        Ws[f"{clf}_tuned"], chosen[f"{clf}_tuned"] = best[2]["W_final"], best[1]
        r = run_analytic_fcl(ccfg, _with_validation(fc, Qval, yval, vrows), mode="fed", label_space="shared",
                             classifier=clf)
        faa[f"{clf}_fed_trval"], Ws[f"{clf}_trval"] = r["FAA"], r["W_final"]
    return faa, Ws, chosen


def stream_baselines(fc, Qval, yval, vrows, seed, n_tasks, head_lr, rounds, batches, batch, only_w=False,
                     crypto="plaintext", centres=None):
    """Classifiers on the frozen features for the same splits, with validation accuracy.
    The weights of ridge and LDA with exchange are returned under "_W" (not for JSON);
    only_w=True computes just those."""
    cfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil")
    cfg.train = TrainConfig(lr=head_lr, rounds_per_task=rounds, batches_per_round=batches, batch_size=batch)
    out = {}
    ccfg = ExperimentConfig(seed=seed, n_tasks=n_tasks, protocol="cil", crypto_mode=crypto)
    ccfg.sign_updates = crypto == "threshold"   # method 2 on frozen features: the sums under encryption

    def val_ok(Ws, lda):
        ok = []
        for W, rows in zip(Ws, vrows):
            F = feature_map(Qval[rows])
            S = F @ W[:-1] + W[-1] if lda else F @ W
            ok.append(S.argmax(1) == yval[rows])
        return ok

    if only_w:
        Wd = {clf: run_analytic_fcl(ccfg, fc, mode="fed", label_space="shared", classifier=clf)["W_final"]
              for clf in ("ridge", "lda")}
        Wc = centre_lda_weights(ccfg, fc, centres)
        if Wc is not None:
            Wd["ldac"] = Wc
        # plaintext: method 2 under CKKS gives the same result
        if TEST_SET in VARIANT_SETS:
            Wd.update(method2_variants(cfg, fc, Qval, yval, vrows, val_ok)[1])
        return {"_W": Wd}
    for m in ("local", "fed"):
        for clf in ("ridge", "lda"):
            r = run_analytic_fcl(ccfg if m == "fed" else cfg, fc, mode=m, label_space="shared", classifier=clf)
            out[f"{clf}_{m}"] = r["FAA"]
            out[f"{clf}_{m}_after_task"] = [float(np.mean(r["R"][t][:t + 1])) for t in range(n_tasks)]
            ok = val_ok(r["W_final"], clf == "lda")
            if m == "fed":
                out.setdefault("_W", {})[clf] = r["W_final"]
            out[f"{clf}_{m}_val"] = float(np.concatenate(ok).mean())
            out[f"{clf}_{m}_val_ok"] = _bits(ok)
        out[f"head_{m}"] = run_aligned_fcl(cfg, fc, mode=m, align=False)["FAA"]
    Wc = centre_lda_weights(ccfg, fc, centres)
    if Wc is not None:
        out["_W"]["ldac"] = Wc
    if TEST_SET in VARIANT_SETS:
        f2, W2, ch2 = method2_variants(cfg, fc, Qval, yval, vrows, val_ok)   # plaintext, see above
        out.update(f2)
        out["_W"].update(W2)
        out["m2_chosen"] = ch2
    out["proto_fed"] = run_analytic_fcl(cfg, fc, mode="fed", label_space="shared", classifier="proto")["FAA"]
    for eps in (8.0, 3.0):
        out[f"ridge_fed_dp{eps:g}"] = run_analytic_fcl(cfg, fc, mode="fed", label_space="shared",
                                                       dp_eps=eps)["FAA"]
        if PROFILE == "v2" and len(fc) >= 3:   # distributed noise needs 3+ clinics; the variant chosen on
            for clf in ("ridge", "proto"):          # development data: prototypes, centring on a noisy mean,
                out[f"{clf}_fed_dp{eps:g}_dist"] = run_analytic_fcl(          # projection to 64 dimensions
                    cfg, fc, mode="fed", label_space="shared", dp_eps=eps, dp_noise="distributed",
                    classifier=clf)["FAA"]
            out[f"proto_fed_dp{eps:g}_dist_center_proj64"] = run_analytic_fcl(
                cfg, fc, mode="fed", label_space="shared", dp_eps=eps, dp_noise="distributed",
                classifier="proto", dp_center=True, dp_proj=64)["FAA"]
    return out


# rounds of exchange per task unless the pilot or --rounds says otherwise; profile v2 uses 5 (most of the
# gain of 15 at a third of the exchanges, measured in v1)
ROUNDS = 5 if PROFILE == "v2" else 15


def parse_tag(tag: str):
    """"deep+ilda+r3" -> (kind with training variants, head init, rounds)."""
    parts = tag.split("+")
    rounds = next((int(x[1:]) for x in parts if re.fullmatch(r"r\d+", x)), ROUNDS)
    init = "lda" if "ilda" in parts else "zero"
    return "+".join(x for x in parts if x != "ilda" and not re.fullmatch(r"r\d+", x)), init, rounds


def choose_config(pilot: dict, setup: str, kind: str, mode: str, rounds: int | None = None):
    """Learning rate, head initialisation and number of rounds with the best mean validation
    accuracy over the MedMNIST pilot runs of the same size regime. The score of a run is the
    accuracy of the better of the two classifiers on the prompt features: the trained head or
    LDA from the sums. With rounds given, only pilot runs with that number of rounds are
    compared (if there are none, runs with the default number).

    When the pilot has no runs for the regime, the mode or the kind, the nearest available
    ones are used (n400 -> n1000, local -> fed, pool -> deep).
    Returns (lr, init or None, rounds, description)."""
    pairs = [(kind, mode), (kind, "fed")] + ([("deep", mode), ("deep", "fed")] if kind == "pool" else [])
    for k_, m_ in pairs:
        for reg in dict.fromkeys((regime(setup), "n1000")):
            table = {}
            for key, v in pilot.items():
                p = key.split("|")
                if not (len(p) == 7 and p[1] == "stream" and p[3] == m_ and p[5] == "plaintext"
                        and regime(p[0]) == reg and p[0].split("_")[0] in MEDMNIST):
                    continue
                base, init, r = parse_tag(p[2])
                if base == k_:
                    table.setdefault((float(p[4][3:]), init, r), {}).setdefault(p[0], []).append(
                        max(v["val_acc"], v.get("val_acc_lda", 0.0)))
            if rounds is not None:
                want = rounds if any(c[2] == rounds for c in table) else ROUNDS
                table = {c: v for c, v in table.items() if c[2] == want}
            if table:
                n_sets = max(len(v) for v in table.values())
                mean = {c: float(np.mean([np.mean(a) for a in v.values()]))
                        for c, v in table.items() if len(v) == n_sets}
                # ties: fewer rounds, then the smaller rate
                best = max(sorted(mean, key=lambda c: (c[2], c[0], c[1])), key=lambda x: mean[x])
                return best[0], (None if best[1] == "zero" else best[1]), (rounds or best[2]), {
                    "lr": best[0], "init": best[1], "rounds": rounds or best[2],
                    "val_by_config": {f"lr={a:g}, init={b}, rounds={c}": mean[(a, b, c)]
                                      for a, b, c in sorted(mean, key=lambda c: (c[2], c[1], c[0]))},
                    "pilot_regime": reg, "pilot_kind": k_, "pilot_mode": m_, "datasets": n_sets}
    raise SystemExit(f"the pilot file has no runs for {kind} prompts in the regime {regime(setup)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--setups", nargs="+", default=DEFAULT_SETUPS, choices=list(SETUPS))
    ap.add_argument("--modes", nargs="+", default=["fed", "local", "joint"],
                    choices=["fed", "local", "joint"])
    ap.add_argument("--kinds", nargs="+", default=["deep"], choices=["deep", "pool", "lora", "lorabig", "full"])
    ap.add_argument("--lrs", type=float, nargs="+", default=None,
                    help="learning rates to run (a pilot); without it --pilot chooses one")
    ap.add_argument("--pilot", default=None, help="pilot results: the learning rate is chosen from them")
    ap.add_argument("--crypto", choices=["plaintext", "ckks", "threshold"], default="plaintext")
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=None,
                    help=f"rounds of exchange per task (default: {ROUNDS} with --lrs, "
                         "chosen from the pilot with --pilot)")
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--head-lr", type=float, default=0.03, help="gradient head on frozen features")
    ap.add_argument("--logit-adjust", nargs="?", const="local", default=None, choices=["local", "relative"])
    ap.add_argument("--local-epochs", type=float, default=0.0)
    ap.add_argument("--init", choices=["zero", "lda"], default=None,
                    help="head before the first task: zeros or the LDA solution of method 2 "
                         "(default: zero with --lrs, chosen from the pilot with --pilot)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "deep_prompts", "deep_prompts.json"))
    ap.add_argument("--fresh", action="store_true", help="start from scratch instead of resuming")
    ap.add_argument("--tokens", type=int, default=5, help="prompt tokens per block of deep prompts (tag +tN)")
    ap.add_argument("--n-test", type=int, default=1600, help="images of the confirm2 test set")
    ap.add_argument("--train-tasks", type=int, default=None,
                    help="train the iterative unit only in the first N tasks; later tasks add only the one-shot sums")
    ap.add_argument("--prompt-blocks", type=int, default=12,
                    help="deep prompts only in the last k blocks; the first 12 - k blocks are computed once per image "
                         "(faster training, fewer values exchanged); 12 = the original method")
    ap.add_argument("--train-on-val", action="store_true",
                    help="post-hoc baseline: every clinic also trains on its validation images, spread evenly over "
                         "its tasks (the hybrid uses them for calibration; this gives a tuned network the same "
                         "labelled images). No hybrid is computed for such runs (its validation would be "
                         "training data)")
    ap.add_argument("--test-set", default="dev",
                    choices=["dev", "confirm", "confirm2", "fresh", "views_fresh", "sites_fresh", "sites_dev",
                             "fresh4"],
                    help="confirm: test images never used during development (see TEST_SET)")
    ap.add_argument("--val-by-group", action="store_true",
                    help="validation images from other patients / slides / smears than the training images "
                         "(independent and two-centre data, where ids exist)")
    ap.add_argument("--nondeterministic", action="store_true",
                    help="allow non-deterministic GPU kernels (faster, runs may differ when repeated)")
    ap.add_argument("--dump", default=None,
                    help="directory for the per-image scores of every classifier (runs of deep prompts with "
                         "exchange, plaintext); a stored run without its scores is run again")
    args = ap.parse_args()
    global TEST_SET, N_TEST2, PROMPT_BLOCKS, TRAIN_TASKS
    TEST_SET = args.test_set
    PROMPT_BLOCKS = args.prompt_blocks
    TRAIN_TASKS = args.train_tasks
    if not 1 <= PROMPT_BLOCKS <= 12:
        raise SystemExit("--prompt-blocks must be 1..12")
    N_TEST2 = args.n_test
    import multicentre
    multicentre.VAL_BY_GROUP = args.val_by_group
    if not args.nondeterministic:                # repeated runs give identical numbers
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if (args.lrs is None) == (args.pilot is None):
        raise SystemExit("give either --lrs (a pilot or a fixed rate) or --pilot FILE")
    if args.crypto == "ckks":
        import core.crypto
        if not core.crypto.HAS_TENSEAL:      # never fall back to simulated encryption in a run labelled ckks
            raise SystemExit("--crypto ckks needs TenSEAL, which cannot be imported here "
                             "(check: python -c \"import tenseal\")")
    if args.fresh and os.path.exists(args.out):
        os.remove(args.out)

    def log(s):
        print(s, flush=True)

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1, ensure_ascii=False)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    pilot = json.load(open(args.pilot, encoding="utf-8")) if args.pilot else None
    bb = Backbone()
    data, val = {}, {}
    for f in sorted({SETUPS[s]["flag"] for s in args.setups}):
        Itr, ytr, Ite, yte, Iv, yv, file_rows = load_split(f)
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        data[f] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        val[f] = (Iv_g, yv, bb.cls_features(Iv_g))
        log(f"[data] {f}: train {len(ytr)}, test {len(yte)}, validation {len(yv)}")
        # the images must be the ones behind the feature file
        if f in INDEPENDENT:
            fp, key, rows = os.path.join(ROOT, features_file("independent")), f"indep_{f}", file_rows
        else:
            from core.datasets import FEDERATIONS
            fp = os.path.join(ROOT, features_file("primary"))
            key = next((n for n, fl, *_ in FEDERATIONS["primary"] if fl == f), None)
            rows = np.arange(len(ytr))
        if key and os.path.exists(fp):
            ref = np.load(fp, allow_pickle=True)
            cos = (data[f][4].cpu().numpy() * ref[f"{key}_Xtr"][rows]).sum(1)
            same = bool(np.array_equal(ytr, np.asarray(ref[f"{key}_ytr"]).ravel()[rows]))
            log(f"[check] {f}: min cosine to the feature file {cos.min():.5f}, labels equal: {same}")
            if cos.min() < 0.999 or not same:
                raise SystemExit("the images do not match the feature file")
        # only the images of the dataset being run stay on the GPU (activate below): with all datasets of a
        # long queue on an 8 GB GPU, Windows pages GPU memory to the system RAM and training slows ~10x
        data[f] = (Itr_g.cpu(),) + data[f][1:2] + (Ite_g.cpu(),) + data[f][3:]
        val[f] = (Iv_g.cpu(),) + val[f][1:]
        del Itr_g, Ite_g, Iv_g
        if DEV != "cpu":
            torch.cuda.empty_cache()

    def activate(flag):
        """Images of flag on the GPU, all others in the system RAM (the computation does not change)."""
        for f in data:
            dev = DEV if f == flag else "cpu"
            if data[f][0].device.type != torch.device(dev).type:
                data[f] = (data[f][0].to(dev),) + data[f][1:2] + (data[f][2].to(dev),) + data[f][3:]
                val[f] = (val[f][0].to(dev),) + val[f][1:]
        if DEV != "cpu":
            torch.cuda.empty_cache()

    for s in args.setups:
        activate(SETUPS[s]["flag"])
        for seed in args.seeds:
            flag = SETUPS[s]["flag"]
            clients, centres = make_clients(SETUPS[s], seed, args.tasks, data)
            pools = ([CENTRE_OF[flag][2] == c for c in centres] if flag in CENTRE_OF else None)
            vrows = val_rows(clients, val[flag][1], seed, pools=pools)
            run_clients, run_data = clients, data
            if args.train_on_val:
                n_tr = len(data[flag][1])
                run_clients = with_val_training(clients, vrows, n_tr, np.asarray(val[flag][1]), seed)
                Itr, ytr_, Ite, yte_, Qtr, Qte = data[flag]
                run_data = dict(data)
                run_data[flag] = (torch.cat([Itr, val[flag][0]]), np.concatenate([ytr_, val[flag][1]]), Ite, yte_,
                                  torch.cat([Qtr, val[flag][2]]), Qte)
            key = f"{s}|stream-frozen|seed={seed}"
            fc = _feature_clients(clients, data)
            Qval_np = val[flag][2].cpu().numpy()
            frozen_W = None
            if key not in done:
                r = stream_baselines(fc, Qval_np, val[flag][1], vrows, seed, args.tasks, args.head_lr,
                                     ROUNDS, args.batches, args.batch, crypto=args.crypto, centres=centres)
                frozen_W = r.pop("_W")
                r["crypto"] = args.crypto
                done[key] = r
                log(f"[stream] {key}  " + "  ".join(f"{k}={v:.4f}" for k, v in done[key].items()
                                                    if isinstance(v, float)))
                save()
            for kind in args.kinds:
                for mode in args.modes:
                    init = None if args.init in (None, "zero") else args.init
                    rounds = args.rounds or ROUNDS
                    if args.lrs is not None:
                        lrs = args.lrs
                    else:
                        lr, pinit, rounds, info = choose_config(pilot, s, kind, "fed" if mode == "joint" else mode,
                                                                args.rounds)
                        done[f"_lr|{regime(s)}|{kind}|{mode}" + (f"|r{args.rounds}" if args.rounds else "")] = info
                        lrs = [lr]
                        if args.init is None:
                            init = pinit
                    if mode == "joint":
                        init, rounds = None, ROUNDS
                    for lr in lrs:
                        tag = kind + {None: "", "local": "+la", "relative": "+rel"}[args.logit_adjust] + (
                            f"+e{args.local_epochs:g}" if args.local_epochs > 0 else "") + (
                            "+ilda" if init else "") + (
                            f"+r{rounds}" if rounds != ROUNDS else "") + (
                            f"+t{args.tokens}" if kind == "deep" and args.tokens != 5 else "") + (
                            f"+pb{args.prompt_blocks}" if kind == "deep" and args.prompt_blocks != 12 else "") + (
                            f"+tt{args.train_tasks}" if args.train_tasks is not None else "") + (
                            "+tv" if args.train_on_val else "")
                        key = f"{s}|stream|{tag}|{mode}|lr={lr:g}|{args.crypto}|seed={seed}"
                        want_dump = bool(args.dump and kind in ("deep", "lora", "lorabig", "full") and mode == "fed")
                        dump_path = (os.path.join(args.dump, re.sub(r"[|=]", "_", key) + ".npz")
                                     if want_dump else None)
                        if key in done and (dump_path is None or os.path.exists(dump_path)):
                            continue
                        old = done.get(key)
                        log(f"[stream] {key}" + ("  (again, for the per-image scores)" if old else ""))
                        dump = {} if dump_path else None
                        if mode == "joint":
                            r = run_prompt_joint(bb, clients, data, val, vrows, seed, kind, lr, args.tasks,
                                                 len(clients) * args.tasks * ROUNDS * args.batches,
                                                 args.batch, log=log, n_tok=args.tokens)
                        else:
                            r = run_prompt_stream(bb, run_clients, run_data, val, vrows, seed, mode, kind, lr,
                                                  args.tasks, rounds, args.batches, args.batch,
                                                  args.crypto, log=log, adjust=args.logit_adjust,
                                                  local_epochs=args.local_epochs, init=init, dump=dump,
                                                  n_tok=args.tokens)
                            log(f"    head FAA {r['FAA']:.4f}  LDA on prompt features {r['FAA_lda']:.4f}  "
                                f"validation {r['val_acc']:.4f}  ({r['seconds']:.0f} s)")
                        if old is not None and abs(old["FAA"] - r["FAA"]) > 1e-9:
                            log(f"    NOTE: FAA differs from the stored run ({old['FAA']:.6f} -> {r['FAA']:.6f})")
                        if dump_path:
                            if frozen_W is None:
                                frozen_W = stream_baselines(fc, Qval_np, val[flag][1], vrows, seed, args.tasks,
                                                            args.head_lr, ROUNDS, args.batches, args.batch,
                                                            only_w=True, crypto=args.crypto, centres=centres)["_W"]
                            dump.update(frozen_scores(fc, Qval_np, vrows, frozen_W))
                            dump["clinic_centre"] = np.array(centres, dtype=np.int16)
                            if flag in CENTRE_OF:
                                dump["test_centre"] = CENTRE_OF[flag][1][dump["test_row"]].astype(np.int16)
                            if not args.train_on_val:
                                r["hybrid"] = encrypted_rule(dump, args.crypto, len(clients), seed)
                                log(f"    hybrid ({r['hybrid']['rule']}, sums through {args.crypto}): FAA "
                                    f"{r['hybrid']['FAA']:.4f}, w {r['hybrid']['w']:g}, "
                                    f"method 2 = {r['hybrid']['m2']}")
                            os.makedirs(args.dump, exist_ok=True)
                            np.savez_compressed(dump_path, **dump)
                        if old is not None and abs(old["FAA"] - r["FAA"]) <= 1e-9:
                            for k in ("train_seconds", "train_gpu_joules"):     # same run: add the measurements
                                old[k] = r.get(k)
                            r = old
                        elif old is not None:        # GPU non-determinism: keep the run the scores belong to
                            r["first_run"] = {"FAA": old["FAA"], "FAA_lda": old.get("FAA_lda")}
                        done[key] = r
                        save()
    save()
    log("\n=== Summary (mean over seeds) ===")
    groups = {}
    for k, v in done.items():
        parts = k.split("|")
        if parts[1] == "stream-frozen":
            for kk, vv in v.items():
                if isinstance(vv, float):
                    groups.setdefault(f"{parts[0]:20s} frozen features: {kk}", []).append(vv)
        elif parts[1] == "stream":
            name = f"{parts[0]:20s} {parts[2]:10s} prompts {parts[3]:5s} {parts[4]} {parts[5]}"
            groups.setdefault(name + ": head", []).append(v["FAA"])
            groups.setdefault(name + ": validation", []).append(v["val_acc"])
            if "FAA_lda" in v:
                groups.setdefault(name + ": LDA on prompt features", []).append(v["FAA_lda"])
    for k in sorted(groups):
        a = np.array(groups[k])
        log(f"  {k:78s} {a.mean():.4f} ± {a.std():.4f}  ({len(a)} seeds)")
    for k, v in done.items():
        if k.startswith("_lr|"):
            log(f"  chosen for {k[4:]}: lr {v['lr']:g}, head init {v['init']}, rounds {v['rounds']}  "
                f"({v['val_by_config']})")


if __name__ == "__main__":
    main()
