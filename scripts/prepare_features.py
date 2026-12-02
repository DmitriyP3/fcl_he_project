#!/usr/bin/env python3
"""Extract frozen ViT-Tiny CLS features (192-d) from MedMNIST.

    python scripts/prepare_features.py --federation primary --mode real
    python scripts/prepare_features.py --federation primary --mode synthetic   # code checks only

Synthetic features have the same layout and are meant for testing the pipeline only.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from core.datasets import FEATURE_DIM, FEDERATIONS  # noqa: E402


def make_synthetic(n_classes: int, n_train: int, n_test: int, seed: int) -> tuple:
    """Anisotropic synthetic features resembling ViT CLS tokens.

    Every sample shares a large common component (mean pairwise cosine ~0.4),
    plus a class component and noise; a linear classifier reaches ~0.75-0.85.
    """
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(FEATURE_DIM)
    common /= np.linalg.norm(common)
    centers = rng.standard_normal((n_classes, FEATURE_DIM))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    A, B, SIGMA = 3.0, 0.72, 0.25   # common component, class component, noise

    def gen(n):
        y = rng.integers(0, n_classes, size=n)
        X = A * common + B * centers[y] + SIGMA * rng.standard_normal((n, FEATURE_DIM))
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        return X.astype(np.float32), y.astype(np.int64)

    Xtr, ytr = gen(n_train)
    Xte, yte = gen(n_test)
    return Xtr, ytr, Xte, yte


def extract_v2(flag: str, n_train: int, n_test: int, batch: int = 128):
    """Profile v2: MedMNIST+ at native 224x224 (scripts/medmnist_images.py), frozen ViT of the profile,
    the same preprocessing as experiments/l2p_real.py (x / 255 - 0.5) / 0.5. Streams the images, so
    the full training sets fit in memory."""
    import medmnist_images as MI
    import timm
    import torch

    from core.profile import BACKBONE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    out = []
    for split, limit in (("train", n_train), ("test", n_test)):
        ds, n_all = MI.medmnist_split(flag, split)
        idx = np.random.default_rng(0).choice(n_all, min(limit, n_all), replace=False)
        X = np.zeros((len(idx), model.num_features), dtype=np.float32)
        done = 0
        with torch.no_grad():
            for pos, ims in MI.stream224(flag, split, idx, chunk=batch):
                x = torch.from_numpy(ims).to(device).permute(0, 3, 1, 2).float() / 255.0
                X[pos] = torch.nn.functional.normalize(model((x - 0.5) / 0.5), dim=1).cpu().numpy()
                done += len(pos)
                print(f"      {split}: {done}/{len(idx)}", end="\r")
        print()
        out += [X, ds.labels[idx].astype(np.int64).ravel()]
    return out


def extract_real(flag: str, n_train: int, n_test: int, batch: int = 128):
    from core.profile import MEDMNIST_SIZE
    if MEDMNIST_SIZE == 224:
        return extract_v2(flag, n_train, n_test, batch)
    import medmnist
    import timm
    import torch
    import torchvision.transforms as T
    from medmnist import INFO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"    device: {device}")

    model = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    info = INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    tf = T.Compose([
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=3) if info["n_channels"] == 1 else T.Lambda(lambda x: x),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    def run(split, limit):
        ds = DataClass(split=split, transform=tf, download=True)
        n = min(limit, len(ds))
        idx = np.random.default_rng(0).choice(len(ds), n, replace=False)
        feats, labels = [], []
        with torch.no_grad():
            for s in range(0, n, batch):
                chunk = idx[s:s + batch]
                imgs = torch.stack([ds[int(i)][0] for i in chunk]).to(device)
                f = torch.nn.functional.normalize(model(imgs), dim=1)
                feats.append(f.cpu().numpy())
                labels.extend(int(ds[int(i)][1][0]) for i in chunk)
                print(f"      {split}: {min(s + batch, n)}/{n}", end="\r")
        print()
        return (np.concatenate(feats).astype(np.float32),
                np.array(labels, dtype=np.int64))

    Xtr, ytr = run("train", n_train)
    Xte, yte = run("test", n_test)
    return Xtr, ytr, Xte, yte


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--federation", choices=list(FEDERATIONS), default="primary")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=800)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    clients = FEDERATIONS[args.federation]
    from core.profile import features_file
    out_path = args.out or features_file(args.federation)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    print(f"Federation: {args.federation} (mode: {args.mode})")
    for _, _, _, modality, source in clients:
        print(f"    {modality} [{source}]")
    print()

    out = {}
    names = []
    for i, (name, flag, n_cls, _, _) in enumerate(clients):
        print(f"[{i + 1}/{len(clients)}] {name} ({flag}, {n_cls} classes)")
        if args.mode == "synthetic":
            Xtr, ytr, Xte, yte = make_synthetic(n_cls, args.n_train, args.n_test, seed=1000 + i)
        else:
            Xtr, ytr, Xte, yte = extract_real(flag, args.n_train, args.n_test)
        out[f"{name}_Xtr"] = Xtr
        out[f"{name}_ytr"] = ytr
        out[f"{name}_Xte"] = Xte
        out[f"{name}_yte"] = yte
        names.append(name)
        print(f"    train={Xtr.shape}, test={Xte.shape}, classes={len(np.unique(ytr))}")

    out["client_names"] = np.array(names)
    out["mode"] = np.array([args.mode])
    out["federation"] = np.array([args.federation])
    np.savez_compressed(out_path, **out)
    print(f"\nSaved: {out_path}")
    if args.mode == "synthetic":
        print("Synthetic features are for pipeline checks only.")


if __name__ == "__main__":
    main()
