#!/usr/bin/env python3
"""Features of independent datasets (not derived from MedMNIST sources).

Images are resized to 224x224 at native resolution (no 28x28 downscaling) and
pass through the frozen ViT-Tiny, as in apps/clinic_tool.py. Train and test are
split by group (patient or slide), taken from the file name with a regular
expression, so no patient appears in both parts.

Supported datasets (extract into data/independent/):

    kather2016  Kather et al., Sci. Rep. 2016: colorectal cancer histology,
                5000 tiles, 8 classes, 10 slides. https://zenodo.org/records/53169
                (Kather_texture_2016_image_tiles_5000.zip)
    malaria     NLM thin blood smear cell images, 27 558 cells, 2 classes,
                200 patients. NLM-Falciparum-Thin-Cell-Images (cell_images.zip)
                https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html

    python scripts/prepare_independent.py
    python scripts/prepare_independent.py --only kather2016
    python scripts/prepare_independent.py --custom NAME FOLDER "GROUP_REGEX"

Writes data/features_independent.npz.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
# name -> (folder names under data/independent, group regex, channels, max images per class)
PRESETS = {
    "kather2016": (["Kather_texture_2016_image_tiles_5000", "kather2016"],
                   r"(CRC-Prim-HE-\d+)", 3, 0),
    # the patient id is everything before "thin": C100P61ThinF..., C37BP2_thinF..., C1_thinF...
    "malaria": (["cell_images", "malaria"], r"^(.+?)_?[tT]hin", 3, 6000),
}


def find_class_root(path):
    """Descend until a folder with at least two image sub-folders is found."""
    for _ in range(4):
        subs = [d for d in sorted(os.listdir(path)) if os.path.isdir(os.path.join(path, d))]
        with_imgs = [d for d in subs if any(f.lower().endswith(IMG_EXT)
                                            for f in os.listdir(os.path.join(path, d)))]
        if len(with_imgs) >= 2:
            return path, with_imgs
        if len(subs) == 1:
            path = os.path.join(path, subs[0])
        else:
            break
    raise SystemExit(f"no class sub-folders with images under {path}")


def collect(root, group_re, limit, rng):
    root, classes = find_class_root(root)
    rx = re.compile(group_re)
    paths, labels, groups, no_group = [], [], [], 0
    for ci, c in enumerate(classes):
        files = sorted(f for f in os.listdir(os.path.join(root, c)) if f.lower().endswith(IMG_EXT))
        if limit and len(files) > limit:
            files = sorted(rng.choice(files, limit, replace=False))
        for f in files:
            m = rx.search(f)
            if not m:
                no_group += 1
            paths.append(os.path.join(root, c, f))
            labels.append(ci)
            groups.append(m.group(1) if m else f"_nogroup_{f}")
    return paths, np.array(labels), np.array(groups), classes, no_group


def split_by_group(labels, groups, test_share, rng, min_per_class=20, tries=500):
    """Whole groups go to the test split until it holds test_share of the images.

    With few groups and unevenly distributed classes a random choice can leave a
    class out of one split; other random group sets are then tried until every
    class appears in both. The choice depends only on class counts.
    """
    all_groups = np.unique(groups)
    K = int(labels.max()) + 1
    target = test_share * len(labels)
    best = None
    for _ in range(tries):
        test_groups, n = [], 0
        for g in rng.permutation(all_groups):
            if n >= target:
                break
            test_groups.append(g)
            n += int((groups == g).sum())
        te = np.isin(groups, test_groups)
        lo = min(min(int((labels[te] == c).sum()), int((labels[~te] == c).sum())) for c in range(K))
        if best is None or lo > best[0]:
            best = (lo, te)
        if lo >= min_per_class:
            break
    te = best[1]
    return ~te, te


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "independent"))
    ap.add_argument("--only", nargs="+", default=None, choices=list(PRESETS))
    ap.add_argument("--custom", nargs=3, action="append", metavar=("NAME", "FOLDER", "REGEX"),
                    help="another dataset: name, folder with class sub-folders, group regex")
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="at most N images per class")
    from core.profile import features_file
    ap.add_argument("--out", default=os.path.join(ROOT, features_file("independent")))
    a = ap.parse_args()

    jobs = []
    for name, (dirs, rx, ch, lim) in PRESETS.items():
        if a.only and name not in a.only:
            continue
        for d in dirs:
            p = os.path.join(a.root, d)
            if os.path.isdir(p):
                jobs.append((name, p, rx, ch, lim))
                break
        else:
            print(f"[{name}] not found in {a.root} (expected: {' or '.join(dirs)}), skipped")
    for name, path, rx in a.custom or []:
        jobs.append((name, path, rx, 3, 0))
    if not jobs:
        raise SystemExit("no datasets to process (see --help)")

    from PIL import Image

    from apps.featurizer import Featurizer
    fz = Featurizer()
    out, names = {}, []
    for name, path, rx, ch, lim in jobs:
        rng = np.random.default_rng(a.seed)
        paths, y, groups, classes, no_group = collect(path, rx, a.limit if a.limit is not None else lim, rng)
        n_groups = len(np.unique(groups))
        if no_group > 0.05 * len(paths) or n_groups < 5:
            raise SystemExit(f"[{name}] no group found for {no_group} of {len(paths)} images "
                             f"({n_groups} groups); check the regex {rx!r}")
        tr, te = split_by_group(y, groups, a.test_share, rng)
        feats = []
        for s in range(0, len(paths), 256):
            imgs = []
            for p in paths[s:s + 256]:
                with Image.open(p) as im:
                    imgs.append(fz.to_medmnist(im, ch, downscale=False).copy())
            feats.append(fz.features(imgs, ch))
            print(f"  [{name}] features: {min(s + 256, len(paths))}/{len(paths)}", end="\r", flush=True)
        X = np.concatenate(feats)
        key = f"indep_{name}"
        out[f"{key}_Xtr"], out[f"{key}_ytr"] = X[tr], y[tr].astype(np.int64)
        out[f"{key}_Xte"], out[f"{key}_yte"] = X[te], y[te].astype(np.int64)
        out[f"{key}_classes"] = np.array(classes)
        out[f"{key}_groups_train"] = np.array(sorted(set(groups[tr])))
        out[f"{key}_groups_test"] = np.array(sorted(set(groups[te])))
        names.append(key)
        overlap = set(groups[tr]) & set(groups[te])
        missing = [classes[c] for c in range(len(classes)) if (y[te] == c).sum() == 0]
        print(f"\n[{name}] {len(classes)} classes, {len(paths)} images: train {int(tr.sum())} "
              f"({len(set(groups[tr]))} groups), test {int(te.sum())} ({len(set(groups[te]))} groups); "
              f"shared groups: {len(overlap)}" + (f"; classes missing from test: {missing}" if missing else ""))
        assert not overlap
    out["client_names"] = np.array(names)
    out["mode"] = np.array(["real_independent"])
    out["federation"] = np.array(["independent"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"Saved: {a.out}")


if __name__ == "__main__":
    main()
