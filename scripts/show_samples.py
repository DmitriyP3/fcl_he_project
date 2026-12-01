#!/usr/bin/env python3
"""Grid of example images per class for every dataset of a federation.

    python scripts/show_samples.py --federation primary --per_class 6 --size 64

Writes figures/samples_<dataset>.png.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.datasets import FEDERATIONS  # noqa: E402


def grid_for(flag: str, title: str, per_class: int, size: int, out_dir: str):
    import medmnist
    from medmnist import INFO

    info = INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    try:
        ds = DataClass(split="test", download=True, size=size)
    except TypeError:        # older medmnist without the size argument
        ds = DataClass(split="test", download=True)

    names = {int(k): v for k, v in info["label"].items()}
    labels = np.array([int(np.asarray(ds[i][1]).ravel()[0]) for i in range(len(ds))])
    rng = np.random.default_rng(0)

    n_cls = len(names)
    fig, axes = plt.subplots(n_cls, per_class,
                             figsize=(1.3 * per_class + 2.2, 1.3 * n_cls + 0.8),
                             squeeze=False)
    for c in range(n_cls):
        idx = np.where(labels == c)[0]
        pick = rng.choice(idx, min(per_class, len(idx)), replace=False) if len(idx) else []
        for j in range(per_class):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(pick):
                img = np.asarray(ds[int(pick[j])][0])
                ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        name = names[c]
        if len(name) > 28:
            name = name[:26] + "…"
        axes[c, 0].text(-0.08, 0.5, f"{c}: {name}\n(n={len(idx)})",
                        transform=axes[c, 0].transAxes, ha="right", va="center",
                        fontsize=9)
    fig.suptitle(f"{title}\n{flag}: {n_cls} classes, test split", fontsize=11)
    fig.tight_layout(rect=(0.18, 0, 1, 0.96))
    path = os.path.join(out_dir, f"samples_{flag}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, n_cls, len(ds)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--federation", choices=list(FEDERATIONS), default="primary")
    ap.add_argument("--per_class", type=int, default=6)
    ap.add_argument("--size", type=int, default=64, help="28, 64, 128 or 224")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for client, flag, _, modality, _ in FEDERATIONS[args.federation]:
        path, n, total = grid_for(flag, f"{client}: {modality}", args.per_class, args.size, args.out)
        print(f"  {path}  ({n} classes, {total} test images)")


if __name__ == "__main__":
    main()
