"""MedMNIST images as uint8 [n, 224, 224, 3], the input of the frozen ViT, for the active profile.

v1 (core/profile.py): the 28x28 images of the medmnist package, PIL bilinear resize to 224, RGB.
v2: MedMNIST+ images at native 224x224 (data/medmnist224/<flag>_224.npz, Zenodo 10519652; the same
    images in the same order as the 28x28 files). The archives are compressed (PathMNIST: 12.6 GB),
    so they are read as a stream and only the requested images are kept; picks are cached in
    data/medmnist224/cache/.
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.profile import MEDMNIST_SIZE  # noqa: E402

DIR224 = os.path.join(ROOT, "data", "medmnist224")


def _member(flag, split):
    path = os.path.join(DIR224, f"{flag}_224.npz")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: download MedMNIST+ (size 224) from "
                         f"https://zenodo.org/records/10519652 or python -c \"import medmnist; "
                         f"medmnist.INFO\" (url_224)")
    return path, f"{split}_images.npy"


def _header(f):
    if f.read(6) != b"\x93NUMPY":
        raise ValueError("not a .npy member")
    major = f.read(2)[0]
    n = int.from_bytes(f.read(2 if major == 1 else 4), "little")
    h = ast.literal_eval(f.read(n).decode("latin1"))
    return h["shape"], np.dtype(h["descr"])


def labels224(flag, split):
    with np.load(os.path.join(DIR224, f"{flag}_224.npz")) as z:
        return z[f"{split}_labels"]


def stream224(flag, split, idx, chunk=256):
    """Yield (positions in idx, images) in increasing order of the image index; only the
    requested images are decoded. Images are RGB uint8 [k, 224, 224, 3]."""
    idx = np.asarray(idx, dtype=np.int64)
    order = np.argsort(idx, kind="stable")
    path, name = _member(flag, split)
    with zipfile.ZipFile(path) as z, z.open(name) as f:
        shape, dt = _header(f)
        per = int(np.prod(shape[1:])) * dt.itemsize
        cur, buf_pos, buf = 0, [], []
        for o in order:
            target = int(idx[o])
            if target < cur:
                raise ValueError("indices must be unique")
            skip = (target - cur) * per
            while skip > 0:
                skip -= len(f.read(min(skip, 64 << 20)))
            im = np.frombuffer(f.read(per), dtype=dt).reshape(shape[1:])
            cur = target + 1
            buf_pos.append(o)
            buf.append(im if im.ndim == 3 else np.repeat(im[..., None], 3, axis=2))
            if len(buf) >= chunk:
                yield np.array(buf_pos), np.stack(buf)
                buf_pos, buf = [], []
        if buf:
            yield np.array(buf_pos), np.stack(buf)


def images224(flag, split, idx):
    """All requested images at once (cached on disk); for picks of up to ~10 000 images."""
    idx = np.asarray(idx, dtype=np.int64)
    key = hashlib.sha1(idx.tobytes()).hexdigest()[:12]
    cache = os.path.join(DIR224, "cache", f"{flag}_{split}_{len(idx)}_{key}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    out = np.zeros((len(idx), 224, 224, 3), dtype=np.uint8)
    for pos, ims in stream224(flag, split, idx):
        out[pos] = ims
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, out)
    return out


def medmnist_split(flag, split):
    """(dataset object of the medmnist package at 28x28, number of images)."""
    import medmnist
    from medmnist import INFO
    ds = getattr(medmnist, INFO[flag]["python_class"])(split=split, download=True)
    return ds, len(ds)


def images(flag, split, idx, ds=None):
    """Images of the active profile for positions idx of a MedMNIST split, uint8 [n,224,224,3]."""
    idx = np.asarray(idx, dtype=np.int64)
    if MEDMNIST_SIZE == 224:
        return images224(flag, split, idx)
    from PIL import Image
    ds = ds if ds is not None else medmnist_split(flag, split)[0]
    return np.stack([np.asarray(Image.fromarray(ds.imgs[int(i)]).resize((224, 224), Image.BILINEAR)
                                .convert("RGB")) for i in idx])
