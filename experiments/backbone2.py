"""Second backbone: run an experiment with DINO ViT-S/16 (timm vit_small_patch16_224.dino) instead of the supervised
ViT-S/16 of profile v2, without changing any file the protocols hash.

The DINO network has the same architecture and the same 384-d [CLS] token as profile v2, but it was pretrained
without labels (self-distillation on ImageNet-1k) instead of with labels on ImageNet-21k. This wrapper
  * keeps FCL_PROFILE=v2 for everything (dimension 384, MedMNIST+ images at 224 x 224),
  * replaces the backbone name and the feature-file suffix in core.profile (feature files data/features_*_dino.npz),
  * replaces the input normalisation by the one DINO was trained with (ImageNet mean and std instead of 0.5 / 0.5),
and then runs the named experiment's main() with the remaining arguments.

    FCL_PROFILE=v2 python experiments/backbone2.py deep_prompts --setups ... --out ...
    FCL_PROFILE=v2 python experiments/backbone2.py prepare_features --federation primary --real
"""
from __future__ import annotations

import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

NAME = "vit_small_patch16_224.dino"
SUFFIX = "_dino"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def patch():
    if os.environ.get("FCL_PROFILE") != "v2":
        raise SystemExit("run with FCL_PROFILE=v2 (dimension 384, images at 224 x 224)")
    import core.profile as P
    P.BACKBONE = NAME
    P.SUFFIX = SUFFIX
    P.PROFILES = dict(P.PROFILES, dino={**P.PROFILES["v2"], "backbone": NAME, "suffix": SUFFIX})
    import torch

    def to_input(u8: torch.Tensor) -> torch.Tensor:
        """uint8 [B,224,224,3] -> tensor [B,3,224,224] normalised as DINO was trained."""
        x = u8.permute(0, 3, 1, 2).float() / 255.0
        m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s

    import l2p_real
    l2p_real.to_input = to_input
    import decrypt_model_privacy as DMP
    DMP.features = dino_features
    return to_input


def dino_features(flag):
    """decrypt_model_privacy.features with the DINO backbone: the same pick of training images (PICK_SEED,
    N_PICK), cached in data/decrypt_model/<flag>_train_dino.npz instead of _train_v2.npz."""
    import decrypt_model_privacy as DMP
    import numpy as np
    import torch

    from core.analytic import feature_map
    path = os.path.join(ROOT, "data", "decrypt_model", f"{flag}_train{SUFFIX}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["F"].astype(np.float64), z["y"].astype(int)
    import medmnist_images as MI
    from l2p_real import DEV, Backbone
    ds, n_all = MI.medmnist_split(flag, "train")
    idx = np.sort(np.random.default_rng(DMP.PICK_SEED).choice(n_all, min(DMP.N_PICK, n_all), replace=False))
    y = ds.labels[idx].astype(np.int64).ravel()
    bb = Backbone()
    F = []
    for s in range(0, len(idx), 2000):
        u8 = torch.from_numpy(MI.images(flag, "train", idx[s:s + 2000], ds)).to(DEV)
        with torch.no_grad():
            F.append(bb.cls_features(u8).double().cpu().numpy())
    F = feature_map(np.concatenate(F))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, F=F.astype(np.float32), y=y, idx=idx)
    return F, y


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    exp = sys.argv[1]
    to_input = patch()
    mod = importlib.import_module(exp)
    if hasattr(mod, "to_input"):
        mod.to_input = to_input
    sys.argv = [os.path.join(ROOT, "experiments", exp + ".py")] + sys.argv[2:]
    print(f"[backbone2] {NAME}, ImageNet normalisation, feature suffix {SUFFIX}", flush=True)
    mod.main()


if __name__ == "__main__":
    main()
