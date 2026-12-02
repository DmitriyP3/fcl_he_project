"""Federations of clinics from two different institutions (multi-centre data).

blood2c   white blood cells, 5 shared classes (basophil, eosinophil, lymphocyte, monocyte,
          neutrophil):
            centre A - Hospital Clinic of Barcelona, PBC dataset (Acevedo et al., Data in
                       Brief 2020; CellaVision DM96, May Gruenwald-Giemsa). No patient ids:
                       random split (as in MedMNIST).
            centre B - Raabin-WBC, Iran (Kouzehkanan et al., Scientific Reports 2022; two
                       microscopes, smartphone cameras, Giemsa). Split by smear: the official
                       Train / TestA split shares smears, so Train and TestA are merged and
                       split again by smear id.
histo2c   colorectal tissue, 7 shared classes (adipose, background, debris incl. mucus,
          lymphocytes, normal mucosa, stroma, tumour):
            centre A - University Medical Center Mannheim, Kather et al. 2016 (Sci. Rep.),
                       split by slide; "complex stroma" has no counterpart and is dropped.
            centre B - NCT Heidelberg, CRC-VAL-HE-7K (Kather et al., PLoS Med. 2019;
                       Macenko-normalised). No patient ids: random split; "muscle" has no
                       counterpart and is dropped, "mucus" joins "debris" as in Kather 2016.

Images are read at full resolution and resized to 224 x 224. Downloads:
    PBC        https://data.mendeley.com/datasets/snkd93bnjr/1   -> data/multicentre/pbc/
    Raabin-WBC https://raabindata.com (Cropped_double_labeled: Train, TestA) -> data/multicentre/raabin/
    Kather 2016 and CRC-VAL-HE-7K: see scripts/prepare_independent.py and scripts/prepare_external_cohort.py
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

BLOOD = ["basophil", "eosinophil", "lymphocyte", "monocyte", "neutrophil"]
HISTO = ["adipose", "background", "debris", "lymphocytes", "mucosa", "stroma", "tumour"]

# centre: (name, list of (folder, class map: sub-folder -> class), group regex or None)
CENTRES = {
    "blood2c": (BLOOD, [
        ("Barcelona (PBC)", [(os.path.join(DATA, "multicentre", "pbc", "PBC_dataset_normal_DIB"),
                              {"basophil": 0, "eosinophil": 1, "lymphocyte": 2, "monocyte": 3,
                               "neutrophil": 4})], None),
        ("Iran (Raabin-WBC)", [(os.path.join(DATA, "multicentre", "raabin", s),
                                {"Basophil": 0, "Eosinophil": 1, "Lymphocyte": 2, "Monocyte": 3,
                                 "Neutrophil": 4}) for s in ("Train", "TestA")],
         r"^(\d+-\d+-\d+-\d+|\d{8})_"),
    ]),
    "histo2c": (HISTO, [
        ("Mannheim (Kather 2016)", [(os.path.join(DATA, "independent", "Kather_texture_2016_image_tiles_5000"),
                                     {"07_ADIPOSE": 0, "08_EMPTY": 1, "05_DEBRIS": 2, "04_LYMPHO": 3,
                                      "06_MUCOSA": 4, "02_STROMA": 5, "01_TUMOR": 6})],
         r"(CRC-Prim-HE-\d+)"),
        ("Heidelberg (CRC-VAL-HE-7K)", [(os.path.join(DATA, "external", "crc_val_he_7k"),
                                         {"ADI": 0, "BACK": 1, "DEB": 2, "MUC": 2, "LYM": 3, "NORM": 4,
                                          "STR": 5, "TUM": 6})], None),
    ]),
}
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def collect(flag: str):
    """paths, labels, groups and centre of every image of the federation."""
    _, centres = CENTRES[flag]
    paths, y, groups, centre = [], [], [], []
    for ci, (name, folders, rx) in enumerate(centres):
        rgx = re.compile(rx) if rx else None
        n0 = len(paths)
        for folder, cmap in folders:
            if not os.path.isdir(folder):
                raise SystemExit(f"{flag}: {name} not found at {folder} (see experiments/multicentre.py)")
            for sub, k in sorted(cmap.items()):
                d = os.path.join(folder, sub)
                for f in sorted(os.listdir(d)):
                    if not f.lower().endswith(IMG_EXT):
                        continue
                    m = rgx.search(f) if rgx else None
                    paths.append(os.path.join(d, f))
                    y.append(k)
                    groups.append(f"{ci}:{m.group(1)}" if m else f"{ci}:file:{sub}/{f}")
                    centre.append(ci)
        if len(paths) == n0:
            raise SystemExit(f"{flag}: no images for {name}")
    return paths, np.array(y), np.array(groups), np.array(centre)


def split(flag: str, seed: int = 0, test_share: float = 0.2):
    """Boolean test mask: by group (slide, smear) where the centre has groups, else by image."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from prepare_independent import split_by_group
    paths, y, groups, centre = collect(flag)
    test = np.zeros(len(y), dtype=bool)
    rng = np.random.default_rng(seed)
    for c in np.unique(centre):
        idx = np.nonzero(centre == c)[0]
        _, te = split_by_group(y[idx], groups[idx], test_share, rng)
        test[idx[te]] = True
    return paths, y, groups, centre, test


def group_val_split(idx, groups, n_train: int, n_val: int, rng, labels=None, min_keep: int = 20):
    """Validation images from other patients / slides / smears than the training images.

    idx: candidate (training-side) image positions; groups: group id of every image. Whole groups,
    in random order, go to validation until it holds n_val images, as long as n_train images stay
    for training and (with labels) every class keeps at least min_keep training images - a group
    holding most of a class (e.g. the only slide with background tiles) stays in training.
    Returns (train positions, validation positions), both shuffled."""
    gs = rng.permutation(np.unique(groups[idx]))
    left = np.bincount(labels[idx]) if labels is not None else None
    keep = np.minimum(min_keep, left) if left is not None else None      # per class, never below this
    val_g, n_v = [], 0
    for g in gs:
        in_g = groups[idx] == g
        k = int(in_g.sum())
        if n_v >= n_val or len(idx) - n_v - k < n_train:
            continue
        if left is not None:
            kg = np.bincount(labels[idx][in_g], minlength=len(left))
            if np.any(left - kg < keep):
                continue
            left = left - kg
        val_g.append(g)
        n_v += k
    is_val = np.isin(groups[idx], val_g)
    return rng.permutation(idx[~is_val]), rng.permutation(idx[is_val])


VAL_BY_GROUP = False      # True: validation from held-out patients / slides / smears where ids exist
                          # (set by experiments/deep_prompts.py --val-by-group)


def load(flag: str, n_train: int, n_test: int, n_val: int, seed: int = 0, test_part: int = 0):
    """Per centre: n_train training images, n_val validation images (from the training groups,
    never given to a clinic) and n_test test images (test_part 0: the first n_test of the shuffled
    held-out images, used during development; 1: the next n_test, for the confirmatory evaluation).
    Returns
    (Itr, ytr, Ite, yte, Ival, yval, centres) with centres = (c_train, c_test, c_val)."""
    from PIL import Image
    paths, y, groups, centre, test = split(flag, seed)
    hidden = np.array([os.path.basename(p).startswith(".") for p in paths])
    rng = np.random.default_rng(seed)
    pick = {"tr": [], "te": [], "va": []}
    has_groups = {c: rx is not None for c, (_, _, rx) in enumerate(CENTRES[flag][1])}
    for c in np.unique(centre):
        tr_idx = rng.permutation(np.nonzero((centre == c) & ~test)[0])
        te_idx = rng.permutation(np.nonzero((centre == c) & test)[0])
        # macOS resource files ("._x.jpg", ".DS_x.jpg") are not images; dropped after the shuffle,
        # so the random draws and every pick that never held such a file stay as they were
        tr_idx, te_idx = (ix[~hidden[ix]] for ix in (tr_idx, te_idx))
        if len(tr_idx) < n_train + n_val:
            raise SystemExit(f"{flag}: centre {c} has {len(tr_idx)} training images, "
                             f"{n_train + n_val} needed")
        if VAL_BY_GROUP and has_groups[int(c)]:
            tr_c, va_c = group_val_split(tr_idx, groups, n_train, n_val, rng, labels=y)
            pick["tr"].append(np.sort(tr_c[:n_train]))
            pick["va"].append(np.sort(va_c[:n_val]))
        else:
            pick["tr"].append(np.sort(tr_idx[:n_train]))
            pick["va"].append(np.sort(tr_idx[n_train:n_train + n_val]))
        pick["te"].append(np.sort(te_idx[test_part * n_test:(test_part + 1) * n_test]))

    def images(ids):
        out = []
        for i in ids:
            with Image.open(paths[int(i)]) as im:
                out.append(np.asarray(im.convert("RGB").resize((224, 224), Image.BILINEAR)))
        return np.stack(out)

    tr, te, va = (np.concatenate(pick[k]) for k in ("tr", "te", "va"))
    return (images(tr), y[tr].astype(np.int64), images(te), y[te].astype(np.int64),
            images(va), y[va].astype(np.int64), (centre[tr], centre[te], centre[va]))


def describe(flag: str, seed: int = 0) -> dict:
    """Images, groups and the split per centre and class (for the report)."""
    classes, centres = CENTRES[flag]
    paths, y, groups, centre, test = split(flag, seed)
    out = {"classes": classes, "centres": []}
    for c, (name, _, rx) in enumerate(centres):
        m = centre == c
        out["centres"].append({
            "name": name, "images": int(m.sum()), "split_by": "group" if rx else "image",
            "groups": int(len(np.unique(groups[m]))) if rx else None,
            "test_groups": int(len(np.unique(groups[m & test]))) if rx else None,
            "train_per_class": np.bincount(y[m & ~test], minlength=len(classes)).tolist(),
            "test_per_class": np.bincount(y[m & test], minlength=len(classes)).tolist()})
    return out


if __name__ == "__main__":
    import json
    for f in CENTRES:
        print(f, json.dumps(describe(f), indent=1))
