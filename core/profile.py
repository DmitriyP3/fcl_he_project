"""Backbone profile: which frozen network and which image resolution the experiments use.

Selected by the environment variable FCL_PROFILE (default "v1", so that the original runs and the
method-1 regression stay reproducible):

    v1  ViT-Tiny (192-d CLS), MedMNIST images 28x28 upscaled to 224   - data/features_*.npz
    v2  ViT-Small (384-d CLS), MedMNIST+ images at native 224x224     - data/features_*_v2.npz

Only strings and numbers live here: core/ does not import torch.
"""
from __future__ import annotations

import os

PROFILES = {
    "v1": {"backbone": "vit_tiny_patch16_224", "dim": 192, "medmnist_size": 28, "suffix": ""},
    "v2": {"backbone": "vit_small_patch16_224", "dim": 384, "medmnist_size": 224, "suffix": "_v2"},
}

PROFILE = os.environ.get("FCL_PROFILE", "v1")
if PROFILE not in PROFILES:
    raise ValueError(f"FCL_PROFILE={PROFILE!r}: expected one of {sorted(PROFILES)}")

BACKBONE = PROFILES[PROFILE]["backbone"]
FEATURE_DIM = PROFILES[PROFILE]["dim"]
MEDMNIST_SIZE = PROFILES[PROFILE]["medmnist_size"]
SUFFIX = PROFILES[PROFILE]["suffix"]


def features_file(name: str) -> str:
    """data/features_<name>.npz of the active profile (v2: data/features_<name>_v2.npz)."""
    return f"data/features_{name}{SUFFIX}.npz"
