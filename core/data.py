"""Load precomputed image features and split each client into sequential tasks.

A client with at least as many classes as tasks is split class-incrementally
(disjoint class groups); otherwise domain-incrementally (same classes,
disjoint portions of the data). Size limits apply per task.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Task:
    task_id: int
    X_train: np.ndarray
    y_train: np.ndarray        # local labels 0..K_t-1
    X_test: np.ndarray
    y_test: np.ndarray
    global_classes: list[int]  # original class ids


@dataclass
class ClientData:
    client_id: int
    name: str
    tasks: list[Task]
    n_classes_total: int       # max number of classes in a single task
    n_classes_all: int = 0     # number of distinct classes of the client (cil head size)


def _split_classes(classes: list[int], n_tasks: int) -> list[list[int]]:
    classes = sorted(classes)
    groups: list[list[int]] = [[] for _ in range(n_tasks)]
    for i, c in enumerate(classes):
        groups[i % n_tasks].append(c)
    return groups


def _domain_incremental_split(y: np.ndarray, n_tasks: int,
                              rng: np.random.Generator) -> list[np.ndarray]:
    idx = rng.permutation(len(y))
    return [np.sort(part) for part in np.array_split(idx, n_tasks)]


def build_client_tasks(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    n_tasks: int, client_id: int, name: str,
    max_train: int, max_test: int,
    rng: np.random.Generator,
    incremental: str = "auto",
) -> ClientData:
    """incremental: class - every task brings new classes; data - every task brings new
    images of all classes; auto - class when there are at least n_tasks classes."""
    all_classes = sorted(set(int(c) for c in np.unique(y_train)))
    class_incremental = (len(all_classes) >= n_tasks) if incremental == "auto" else incremental == "class"
    if class_incremental:
        groups = _split_classes(all_classes, n_tasks)
        split_tr = split_te = None
    else:
        groups = [all_classes for _ in range(n_tasks)]
        split_tr = _domain_incremental_split(y_train, n_tasks, rng)
        split_te = _domain_incremental_split(y_test, n_tasks, rng)

    tasks: list[Task] = []
    n_classes_total = 0
    for t, group in enumerate(groups):
        if class_incremental:
            tr_mask = np.isin(y_train, group)
            te_mask = np.isin(y_test, group)
            Xtr, ytr = X_train[tr_mask], y_train[tr_mask]
            Xte, yte = X_test[te_mask], y_test[te_mask]
        else:
            Xtr, ytr = X_train[split_tr[t]], y_train[split_tr[t]]
            Xte, yte = X_test[split_te[t]], y_test[split_te[t]]

        if len(Xtr) > max_train:
            idx = rng.choice(len(Xtr), max_train, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
        if len(Xte) > max_test:
            idx = rng.choice(len(Xte), max_test, replace=False)
            Xte, yte = Xte[idx], yte[idx]

        remap = {c: i for i, c in enumerate(group)}
        ytr_local = np.array([remap[int(c)] for c in ytr], dtype=np.int64)
        yte_local = np.array([remap[int(c)] for c in yte], dtype=np.int64)

        if len(Xtr) == 0 or len(Xte) == 0:
            print(f"    WARNING: client '{name}' task {t} is empty "
                  f"(train={len(Xtr)}, test={len(Xte)}); use fewer tasks.")

        tasks.append(Task(
            task_id=t,
            X_train=Xtr.astype(np.float32), y_train=ytr_local,
            X_test=Xte.astype(np.float32), y_test=yte_local,
            global_classes=group,
        ))
        n_classes_total = max(n_classes_total, len(group))

    n_classes_all = int(max(max(t.global_classes) for t in tasks)) + 1
    return ClientData(client_id=client_id, name=name,
                      tasks=tasks, n_classes_total=n_classes_total,
                      n_classes_all=n_classes_all)


def load_features(path: str) -> dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Feature file not found: {path}\n"
            f"Run first:  python scripts/prepare_features.py"
        )
    return dict(np.load(path, allow_pickle=True))


def build_federation(cfg, verbose: bool = True) -> list[ClientData]:
    """Clients with their task sequences.

    The npz file holds <name>_Xtr, <name>_ytr, <name>_Xte, <name>_yte for every
    client and the list `client_names`.
    """
    data = load_features(cfg.features_path)
    names = [str(n) for n in data["client_names"]]
    rng = np.random.default_rng(cfg.seed)

    if len(names) < cfg.n_clients and verbose:
        print(f"  WARNING: {cfg.n_clients} clients requested, the feature file has "
              f"{len(names)}; running with {len(names)}.")

    clients: list[ClientData] = []
    for i, name in enumerate(names[: cfg.n_clients]):
        cd = build_client_tasks(
            X_train=data[f"{name}_Xtr"], y_train=data[f"{name}_ytr"],
            X_test=data[f"{name}_Xte"], y_test=data[f"{name}_yte"],
            n_tasks=cfg.n_tasks, client_id=i, name=name,
            max_train=cfg.max_train_per_client,
            max_test=cfg.max_test_per_client,
            rng=rng,
        )
        clients.append(cd)
        if verbose:
            sizes = [(len(t.X_train), len(t.X_test), len(t.global_classes))
                     for t in cd.tasks]
            print(f"  client {i} ({name}): tasks={len(cd.tasks)}, "
                  f"(train, test, classes) per task: {sizes}")
    return clients
