#!/usr/bin/env python3
"""Method 2 with richer frozen features (results/deep_prompts/confirm_rich_protocol.json).

The one-shot exchange of method 2 sends the encrypted sums G = sum f f^T and C = sum f y^T. Its accuracy is limited
by the frozen feature f; under encryption the cost grows with dim(f)^2. Here f is built from several blocks of the
same frozen ViT-Small:
  cls12   [CLS] after block 12 (the feature of the paper, 384-d, 19-20 ciphertexts per clinic and task)
  rich    [CLS] and mean of the patch tokens after blocks 9 and 12 (1536-d, 291-293 ciphertexts)
  richB   [CLS] after blocks 6, 9 and 12 (1152-d, 165 ciphertexts)
Every part passes the final LayerNorm, is L2-normalised, the parts are concatenated and normalised again.

The clinics, tasks and seeds are those of experiments/deep_prompts.py (make_clients), the classifier is method 2
(core.analytic.run_analytic_fcl, LDA, one exchange per task). The per-image test scores are stored in the order of
the per-image scores of deep_prompts.py --dump, so that experiments/confirm_stats.py can compare them per image with
the stored runs of LoRA, prompts and the whole network.

    python experiments/rich_method2.py --test-set confirm2 --setups blood_n1000 ... --seeds 31 ... 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deep_prompts as DP  # noqa: E402
import torch  # noqa: E402

from core.analytic import feature_map, run_analytic_fcl  # noqa: E402
from core.config import ExperimentConfig  # noqa: E402

KINDS = {"cls12": ["cls12"], "rich": ["cls9", "pm9", "cls12", "pm12"], "richB": ["cls6", "cls9", "cls12"]}


@torch.no_grad()
def block_features(model, u8: np.ndarray, device: str, batch: int = 64) -> dict:
    """[CLS] and patch mean after the final LayerNorm, after blocks 6, 9 and 12."""
    out = {}
    for i in range(0, len(u8), batch):
        x = DP.to_input(torch.from_numpy(u8[i:i + batch]).to(device))
        t = model.norm_pre(model._pos_embed(model.patch_embed(x)))
        for b, blk in enumerate(model.blocks):
            t = blk(t)
            if b + 1 in (6, 9, 12):
                z = model.norm(t)
                out.setdefault(f"cls{b + 1}", []).append(z[:, 0].float().cpu().numpy())
                if b + 1 in (9, 12):
                    out.setdefault(f"pm{b + 1}", []).append(z[:, 1:].mean(1).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def combine(F: dict, kind: str) -> np.ndarray:
    return feature_map(np.concatenate([feature_map(F[k]) for k in KINDS[kind]], axis=1))


def features_of(flag: str, test_set: str, cache_dir: str, device: str):
    """Block features of the training, test and validation images (validation: the pick of load_split)."""
    path = os.path.join(cache_dir, f"{flag}_{test_set}.npz")
    z = dict(np.load(path)) if os.path.exists(path) else {}
    if not z or "yva" not in z:
        import timm

        from core.profile import BACKBONE
        model = timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval().to(device)
        Itr, ytr, Ite, yte, Iva, yva, _ = DP.load_split(flag)
        if not z:
            z.update(ytr=ytr, yte=yte, **{f"tr_{k}": v for k, v in block_features(model, Itr, device).items()},
                     **{f"te_{k}": v for k, v in block_features(model, Ite, device).items()})
        z.update(yva=yva, **{f"va_{k}": v for k, v in block_features(model, Iva, device).items()})
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **z)
    part = lambda p: {k[3:]: z[k] for k in z if k.startswith(p)}  # noqa: E731
    return part("tr_"), z["ytr"], part("te_"), z["yte"], part("va_"), z["yva"]


def test_scores(fc, W_list) -> np.ndarray:
    """LDA scores F W + b for every test image of every clinic and task (order of deep_prompts frozen_scores)."""
    te = []
    for cd, W in zip(fc, W_list):
        for tk in cd.tasks:
            te.append((feature_map(tk.X_test) @ W[:-1] + W[-1]).astype(np.float32))
    return np.concatenate(te)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", choices=["dev", "confirm2", "fresh"], required=True)
    ap.add_argument("--n-test", type=int, default=1600)
    ap.add_argument("--setups", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--crypto", default="plaintext", choices=["plaintext", "ckks"])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "features_rich_v2"))
    ap.add_argument("--dump", required=True, help="directory for the per-image scores")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    DP.TEST_SET, DP.N_TEST2 = args.test_set, args.n_test
    torch.set_num_threads(4)
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    os.makedirs(args.dump, exist_ok=True)
    feats = {}
    for s in args.setups:
        flag = DP.SETUPS[s]["flag"]
        if flag not in feats:
            t0 = time.time()
            feats[flag] = features_of(flag, args.test_set, args.cache, args.device)
            print(f"[features] {flag}: {len(feats[flag][1])} train, {len(feats[flag][3])} test "
                  f"({time.time() - t0:.0f} s)", flush=True)
        Ftr, ytr, Fte, yte, _, _ = feats[flag]
        for seed in args.seeds:
            key = f"{s}|rich|{args.crypto}|seed={seed}"
            if key in done:
                continue
            base = {flag: (None, ytr, None, yte, None, None)}
            clients, _ = DP.make_clients(DP.SETUPS[s], seed, args.tasks, base)
            rec, dump = {}, {}
            for kind in KINDS:
                data = {flag: (None, ytr, None, yte, torch.from_numpy(combine(Ftr, kind)),
                               torch.from_numpy(combine(Fte, kind)))}
                fc = DP._feature_clients(clients, data)
                cfg = ExperimentConfig(seed=seed, n_tasks=args.tasks, protocol="cil", crypto_mode=args.crypto)
                r = run_analytic_fcl(cfg, fc, mode="fed", label_space="shared", classifier="lda")
                d = fc[0].tasks[0].X_train.shape[1]
                rec[kind] = {"FAA": float(r["FAA"]), "dim": int(d), "stat_floats": r.get("stat_floats")}
                dump[f"test_{kind}"] = test_scores(fc, r["W_final"])
                dump[f"W_lda_{kind}"] = np.stack(r["W_final"]).astype(np.float32)
                if kind in ("rich", "cls12"):   # ridge as well: the hybrid rule chooses between ridge and LDA
                    rr = run_analytic_fcl(cfg, fc, mode="fed", label_space="shared", classifier="ridge")
                    rec[f"{kind}_ridge"] = {"FAA": float(rr["FAA"])}
                    dump[f"W_ridge_{kind}"] = np.stack(rr["W_final"]).astype(np.float32)
            rows, ys, cl, tk = [], [], [], []
            for i, (cd, _) in enumerate(clients):
                for j, t in enumerate(cd.tasks):
                    rows.append(t.X_test[:, 0].astype(np.int32))
                    ys.append(np.asarray(t.global_classes)[t.y_test])
                    cl.append(np.full(len(t.y_test), i, dtype=np.int16))
                    tk.append(np.full(len(t.y_test), j, dtype=np.int16))
            dump.update(test_row=np.concatenate(rows), test_y=np.concatenate(ys).astype(np.int16),
                        test_clinic=np.concatenate(cl), test_task=np.concatenate(tk))
            np.savez_compressed(os.path.join(args.dump, f"{s}_{args.crypto}_seed_{seed}.npz"), **dump)
            done[key] = rec
            json.dump(done, open(args.out, "w", encoding="utf-8"), indent=1)
            print(f"[run] {key}: " + "  ".join(f"{k} {v['FAA']:.4f}" for k, v in rec.items()), flush=True)


if __name__ == "__main__":
    main()
