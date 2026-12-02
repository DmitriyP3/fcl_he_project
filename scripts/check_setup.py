#!/usr/bin/env python3
"""Check that the environment is ready for real runs (dependencies, TenSEAL, MedMNIST download).

    python scripts/check_setup.py
"""
from __future__ import annotations

import sys


def check(name: str, fn) -> bool:
    try:
        msg = fn()
        print(f"  [ OK ]  {name}: {msg}")
        return True
    except Exception as e:
        print(f"  [FAIL]  {name}: {str(e)[:110]}")
        return False


def c_numpy():
    import numpy
    return f"version {numpy.__version__}"


def c_tenseal():
    import tenseal as ts
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60, 40, 40, 60])
    ctx.global_scale = 2 ** 40
    a = ts.ckks_vector(ctx, [1.0, 2.0, 3.0])
    b = ts.ckks_vector(ctx, [4.0, 5.0, 6.0])
    s = (a + b).decrypt()
    err = max(abs(s[i] - v) for i, v in enumerate([5.0, 7.0, 9.0]))
    return f"homomorphic addition works, error {err:.2e}"


def c_torch():
    import torch
    return f"version {torch.__version__}, cuda={torch.cuda.is_available()}"


def c_timm():
    import timm
    return f"version {timm.__version__}"


def c_vit():
    import timm
    m = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0)
    n = sum(p.numel() for p in m.parameters())
    return f"ViT-Tiny loaded, {n:,} parameters"


def c_medmnist():
    import medmnist
    from medmnist import INFO
    return f"version {medmnist.__version__}, {len(INFO)} datasets"


def c_download():
    import medmnist
    from medmnist import INFO
    flag = "breastmnist"          # the smallest one, 780 images
    DataClass = getattr(medmnist, INFO[flag]["python_class"])
    ds = DataClass(split="test", download=True)
    return f"{flag} downloaded, {len(ds)} test images"


def c_mhe():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    from core import mhe
    if not mhe.available():
        raise RuntimeError("not built (python scripts/build_mhe.py)")
    return mhe.binary()


def main():
    print("Environment check\n")
    print("Required:")
    core_ok = check("numpy", c_numpy)
    ts_ok = check("tenseal", c_tenseal)
    print("\nThreshold CKKS (optional):")
    check("mhe", c_mhe)
    print("\nFeatures from images:")
    t_ok = check("torch", c_torch)
    tm_ok = check("timm", c_timm)
    mm_ok = check("medmnist", c_medmnist)
    vit_ok = check("pretrained ViT-Tiny", c_vit) if tm_ok else False
    dl_ok = check("MedMNIST download", c_download) if mm_ok else False

    print("\n" + "-" * 62)
    if not core_ok:
        print("  Install numpy: pip install numpy")
        sys.exit(1)
    if core_ok and ts_ok and t_ok and tm_ok and mm_ok and vit_ok and dl_ok:
        print("  Ready for real runs.")
    else:
        if not ts_ok:
            print("  CKKS: pip install tenseal")
        if not (t_ok and tm_ok and mm_ok):
            print("  Real images: pip install torch torchvision timm medmnist")
        if mm_ok and not dl_ok:
            print("  MedMNIST download failed (network, proxy or zenodo.org unreachable);")
            print("  the .npz files can be placed in ~/.medmnist/ manually.")
        print("  Synthetic features still work: "
              "python scripts/prepare_features.py --federation primary --mode synthetic")
    print("-" * 62)


if __name__ == "__main__":
    main()
