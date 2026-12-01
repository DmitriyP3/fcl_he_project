#!/usr/bin/env python3
"""Features of native-resolution image cohorts (ViT-Tiny CLS, 192-d).

    task               training data (MedMNIST)     cohort
    -----------------  ---------------------------  ------------------------------
    CRC histology      PathMNIST / NCT-CRC-HE-100K  CRC-VAL-HE-7K
    chest X-ray        PneumoniaMNIST / Kermany     COVID-19 Radiography Database
    blood microscopy   BloodMNIST / PBC             Raabin-WBC

These cohorts are NOT independent of MedMNIST: CRC-VAL-HE-7K is the test split
of PathMNIST, and the Normal and Viral Pneumonia classes of the COVID-19
Radiography Database come from the Kermany dataset behind PneumoniaMNIST. They
only show that results hold on native-resolution images. Independent data are
prepared by scripts/prepare_independent.py.

Expected layout (one sub-folder per class):

    data/external/crc_val_he_7k/ADI/*.tif ...
    data/external/covid_radiography/Normal/*.png, .../Viral Pneumonia/*.png
    data/external/raabin_wbc/Neutrophil/*.jpg ...

    python scripts/prepare_external_cohort.py --root data/external
    python scripts/prepare_external_cohort.py --list
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.profile import FEATURE_DIM  # noqa: E402

EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

COHORTS = {
    "histology": {
        "client": "clinic_histology_ext",
        "dir": "crc_val_he_7k",
        "modality": "colorectal cancer histology",
        "source": "CRC-VAL-HE-7K, Kather et al. (the PathMNIST test split)",
        "independent": False,
        "url": "https://zenodo.org/records/1214456",
        "internal": "PathMNIST / NCT-CRC-HE-100K",
        "classes": {
            "ADI": 0, "BACK": 1, "DEB": 2, "LYM": 3, "MUC": 4,
            "MUS": 5, "NORM": 6, "STR": 7, "TUM": 8,
        },
    },
    "xray": {
        "client": "clinic_xray_ext",
        "dir": "covid_radiography",
        "modality": "chest radiography",
        "source": "COVID-19 Radiography Database (Normal and Viral Pneumonia come from Kermany et al.)",
        "independent": False,
        "url": "https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database",
        "internal": "PneumoniaMNIST / Kermany et al.",
        "classes": {
            "Normal": 0, "NORMAL": 0, "normal": 0,
            "Viral Pneumonia": 1, "VIRAL_PNEUMONIA": 1, "Pneumonia": 1,
            "PNEUMONIA": 1, "pneumonia": 1,
        },
    },
    "blood": {
        "client": "clinic_blood_ext",
        "dir": "raabin_wbc",
        "modality": "peripheral blood leukocyte microscopy",
        "source": "Raabin-WBC",
        "url": "https://raabindata.com/free-data/",
        "internal": "BloodMNIST / PBC, Acevedo et al.",
        "classes": {
            "Neutrophil": 0, "neutrophil": 0, "NEUTROPHIL": 0,
            "Eosinophil": 1, "eosinophil": 1, "EOSINOPHIL": 1,
            "Basophil": 2, "basophil": 2, "BASOPHIL": 2,
            "Lymphocyte": 3, "lymphocyte": 3, "LYMPHOCYTE": 3,
            "Monocyte": 4, "monocyte": 4, "MONOCYTE": 4,
        },
    },
}


def scan_imagefolder(root: str, class_map: dict):
    paths, labels = [], []
    if not os.path.isdir(root):
        return paths, labels
    for entry in sorted(os.listdir(root)):
        sub = os.path.join(root, entry)
        if not os.path.isdir(sub) or entry not in class_map:
            continue
        lab = class_map[entry]
        for fn in sorted(os.listdir(sub)):
            if fn.lower().endswith(EXTS):
                paths.append(os.path.join(sub, fn))
                labels.append(lab)
    return paths, labels


def _fallback_features(paths, labels):
    """Pixel projection to 192-d without torch; only for testing the pipeline."""
    from PIL import Image
    feats = []
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((48, 48))
        a = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
        blocks = np.array_split(a, FEATURE_DIM)
        v = np.array([b.mean() for b in blocks], dtype=np.float32)
        v = v / (np.linalg.norm(v) + 1e-8)
        feats.append(v)
        if (i + 1) % 200 == 0:
            print(f"      {i + 1}/{len(paths)}", end="\r")
    return (np.stack(feats).astype(np.float32),
            np.array(labels, dtype=np.int64))


def extract_features(paths, labels, n_limit: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    if len(paths) > n_limit:
        idx = rng.choice(len(paths), n_limit, replace=False)
        paths = [paths[i] for i in idx]
        labels = [labels[i] for i in idx]

    try:
        import timm
        import torch
        import torchvision.transforms as T
        from PIL import Image
    except ImportError:
        print("      [torch/timm not available: pixel projection, not for results]")
        return _fallback_features(paths, labels)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from core.profile import BACKBONE
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    tf = T.Compose([
        T.Resize((224, 224)),
        T.Lambda(lambda im: im.convert("RGB")),
        T.ToTensor(),
        T.Normalize([0.5] * 3, [0.5] * 3),
    ])

    feats = []
    B = 64
    with torch.no_grad():
        for s in range(0, len(paths), B):
            batch = paths[s:s + B]
            imgs = torch.stack([tf(Image.open(p)) for p in batch]).to(device)
            f = torch.nn.functional.normalize(model(imgs), dim=1)
            feats.append(f.cpu().numpy())
            print(f"      {min(s + B, len(paths))}/{len(paths)}", end="\r")
    print()
    return (np.concatenate(feats).astype(np.float32),
            np.array(labels, dtype=np.int64))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/external")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=600)
    from core.profile import features_file
    ap.add_argument("--out", default=features_file("cohort"))
    ap.add_argument("--test_frac", type=float, default=0.25)
    ap.add_argument("--list", action="store_true", help="show where to download the cohorts")
    args = ap.parse_args()

    if args.list:
        for key, c in COHORTS.items():
            print(f"[{key}]  {c['modality']}")
            print(f"    training data : {c['internal']}")
            print(f"    cohort        : {c['source']}")
            print(f"    download      : {c['url']}")
            print(f"    place into    : {os.path.join(args.root, c['dir'])}/<CLASS>/*")
            print()
        return

    out, names, report = {}, [], []
    for key, c in COHORTS.items():
        root = os.path.join(args.root, c["dir"])
        print(f"[{key}] {c['modality']}: {c['source']}")
        if not c.get("independent", True):
            print("    note: not independent of the training data")
        paths, labels = scan_imagefolder(root, c["classes"])
        if not paths:
            print(f"    skipped: no images in {root} (download: {c['url']})")
            report.append((key, 0, 0))
            continue
        print(f"    {len(paths)} images, {len(set(labels))} classes")

        # stratified train/test split
        labels_arr = np.array(labels)
        rng = np.random.default_rng(42)
        tr_idx, te_idx = [], []
        for lab in np.unique(labels_arr):
            ids = np.where(labels_arr == lab)[0]
            rng.shuffle(ids)
            cut = max(1, int(len(ids) * args.test_frac))
            te_idx.extend(ids[:cut])
            tr_idx.extend(ids[cut:])

        Xtr, ytr = extract_features([paths[i] for i in tr_idx],
                                    [labels[i] for i in tr_idx], args.n_train)
        Xte, yte = extract_features([paths[i] for i in te_idx],
                                    [labels[i] for i in te_idx], args.n_test)

        name = c["client"]
        out[f"{name}_Xtr"], out[f"{name}_ytr"] = Xtr, ytr
        out[f"{name}_Xte"], out[f"{name}_yte"] = Xte, yte
        names.append(name)
        report.append((key, len(Xtr), len(Xte)))
        print(f"    features: train={Xtr.shape}, test={Xte.shape}")

    if not names:
        print("\nNo cohort found; run with --list for download links.")
        sys.exit(1)

    out["client_names"] = np.array(names)
    out["mode"] = np.array(["real_external_cohort"])
    out["federation"] = np.array(["cohort"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"\nSaved: {args.out}")
    for key, ntr, nte in report:
        print(f"    {key:<12} " + (f"train={ntr}, test={nte}" if ntr else "not found"))


if __name__ == "__main__":
    main()
