#!/usr/bin/env python3
"""Which frozen backbone and which image resolution (development data only).

LDA on frozen [CLS] features (L2-normalised, the classifier of method 2) trained on 3000 training
images of a MedMNIST dataset and tested on the 800 development test images (the rng(0) pick used by
all development runs; the confirmatory test images are not touched). Compared:

    vit_tiny_patch16_224  on the 28x28 images upscaled to 224 (profile v1) and on MedMNIST+ 224x224
    vit_small_patch16_224 on MedMNIST+ 224x224 (profile v2)
    vit_base_patch16_224  on MedMNIST+ 224x224

with the feature size, the time per image on the GPU and the number of CKKS ciphertexts of the sums
of method 2 (d(d+1)/2 + dK + K values, 4096 per ciphertext).

    python experiments/backbone_pilot.py --out results/backbone_pilot.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from core.analytic import feature_map, lda_weights  # noqa: E402

MODELS = ["vit_tiny_patch16_224", "vit_small_patch16_224", "vit_base_patch16_224"]
FLAGS = ["bloodmnist", "pathmnist", "organamnist", "dermamnist", "tissuemnist"]


def images(flag, split, idx, size):
    import medmnist_images as MI
    from PIL import Image
    if size == 224:
        return MI.images224(flag, split, idx)
    ds, _ = MI.medmnist_split(flag, split)
    return np.stack([np.asarray(Image.fromarray(ds.imgs[int(i)]).resize((224, 224), Image.BILINEAR).convert("RGB"))
                     for i in idx])


def features(model, u8, dev, bs=128):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), bs):
            x = torch.from_numpy(u8[i:i + bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", enabled=(dev == "cuda")):
                out.append(model((x - 0.5) / 0.5).float().cpu().numpy())
    return np.concatenate(out)


def lda_acc(Ftr, ytr, Fte, yte, K):
    F = feature_map(Ftr)
    Y = np.eye(K)[ytr]
    W, b = lda_weights(F.T @ F, F.T @ Y, Y.sum(0))
    return float(((feature_map(Fte) @ W + b).argmax(1) == yte).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flags", nargs="+", default=FLAGS)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "backbone_pilot.json"))
    args = ap.parse_args()
    import medmnist_images as MI
    import timm
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    for flag in args.flags:
        _, ntr = MI.medmnist_split(flag, "train")
        ds_te, nte = MI.medmnist_split(flag, "test")
        ds_tr, _ = MI.medmnist_split(flag, "train")
        itr = np.random.default_rng(0).choice(ntr, min(3000, ntr), replace=False)
        ite = np.random.default_rng(0).choice(nte, min(800, nte), replace=False)
        ytr, yte = ds_tr.labels[itr].ravel().astype(int), ds_te.labels[ite].ravel().astype(int)
        K = int(max(ytr.max(), yte.max())) + 1
        imgs = {}
        for name in MODELS:
            m = timm.create_model(name, pretrained=True, num_classes=0).eval().to(dev)
            for size in ((28, 224) if name == MODELS[0] else (224,)):
                key = f"{flag}|{name}|{size}"
                if key in out:
                    continue
                if size not in imgs:
                    imgs[size] = (images(flag, "train", itr, size), images(flag, "test", ite, size))
                tr, te = imgs[size]
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
                Ftr = features(m, tr, dev)
                if dev == "cuda":
                    torch.cuda.synchronize()
                ms = (time.time() - t) / len(tr) * 1000
                d = Ftr.shape[1]
                out[key] = {"dataset": flag, "backbone": name, "image_size": size, "dim": d,
                            "lda_acc": lda_acc(Ftr, ytr, features(m, te, dev), yte, K),
                            "ms_per_image": ms, "params": int(sum(p.numel() for p in m.parameters())),
                            "method2_ciphertexts": math.ceil((d * (d + 1) // 2 + d * K + K) / 4096)}
                print(f"{flag:12s} {name:24s} {size:3d}  LDA {out[key]['lda_acc']:.4f}  {ms:.2f} ms/img  "
                      f"{out[key]['method2_ciphertexts']} ciphertexts", flush=True)
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=1)
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
