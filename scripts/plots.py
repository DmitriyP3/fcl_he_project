#!/usr/bin/env python3
"""Figures from results/**.json (figures without data are skipped).

    fig_R_matrix.png     accuracy matrix R
    fig_crypto.png       FAA and forgetting: plaintext vs CKKS
    fig_sensitivity.png  amplified CKKS error
    fig_attack.png       membership-inference AUC per observation level and normalisation
    fig_comm.png         upload size of different units of encryption (log scale)

    python scripts/plots.py --results results/crypto_cil15 --out figures/crypto_cil15
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def load(results_dir, name):
    hits = glob.glob(os.path.join(results_dir, "**", name), recursive=True)
    if not hits:
        return None
    path = max(hits, key=os.path.getmtime)
    with open(path, encoding="utf-8") as f:
        return json.load(f), path


def fig_R(data, out):
    res = data["results"]
    pick = [r for r in res if r.get("mode") == "plaintext"] or res
    R = np.array(pick[0]["R"])
    T = R.shape[0]
    M = np.where(np.tril(np.ones_like(R)) > 0, R, np.nan)
    fig, ax = plt.subplots(figsize=(1.6 * T + 2, 1.4 * T + 1.5))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    for i in range(T):
        for j in range(i + 1):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center",
                    color="white" if R[i, j] < 0.6 else "black")
    ax.set_xticks(range(T), [f"task {j}" for j in range(T)])
    ax.set_yticks(range(T), [f"after {i}" for i in range(T)])
    ax.set_title("Accuracy on each task during training")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_crypto(data, out):
    s = data["summary"]
    modes = ["plaintext", "ckks"]
    labels = ["plaintext", "CKKS"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, key, title in [(axes[0], "FAA", "Final average accuracy (FAA)"),
                           (axes[1], "Forgetting", "Forgetting")]:
        vals = [s[m][f"{key}_mean"] for m in modes]
        errs = [s[m][f"{key}_std"] for m in modes]
        ax.bar(labels, vals, yerr=errs, capsize=6, color=["#4C72B0", "#DD8452"])
        ax.set_title(title)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom")
    fig.suptitle(f"Plaintext vs CKKS aggregation ({s['plaintext']['n_seeds']} seeds)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_sensitivity(data, out):
    rows = data["results"]
    k = [r["amplify"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(k, [abs(r["dFAA"]) for r in rows], "o-", label="|dFAA|")
    ax.plot(k, [abs(r["dForgetting"]) for r in rows], "s-", label="|dForgetting|")
    ax.axhline(0.01, ls="--", c="gray", lw=1, label="0.01")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xlabel("amplification of the measured CKKS error")
    ax.set_ylabel("deviation from plaintext")
    ax.set_title("CKKS error margin")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_attack(data, out):
    s = data["summary"]
    obs = ["slot_plain", "slot_keys_only", "aggregate_slot",
           "total_norm", "ciphertext", "ciphertext_len"]
    names = ["per-slot update\n(no encryption)", "keys only\n(prompts encrypted)",
             "sum of updates\n(secure aggregation)", "update norm\nonly",
             "CKKS ciphertext\n(mean byte)", "ciphertext\nlength"]
    defs = ["none", "global", "percomponent"]
    dnames = ["no\nnormalisation", "global\nnormalisation", "per-component\nnormalisation"]
    A = np.array([[s.get(f"{o}|{d}", {}).get("AUC_mean", np.nan) for d in defs] for o in obs])
    fig, ax = plt.subplots(figsize=(8.5, 6))
    im = ax.imshow(A, vmin=0.4, vmax=1.0, cmap="RdYlGn_r", aspect="auto")
    for i in range(len(obs)):
        for j in range(len(defs)):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center")
    ax.set_xticks(range(len(defs)), dnames)
    ax.set_yticks(range(len(obs)), names)
    ax.set_title("Membership-inference AUC\n(0.5 = random guessing)", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_comm(data, out):
    rows = [r for r in data["rows"]
            if "N=500" not in r["approach"] and "N=3000" not in r["approach"]]

    def short(a):
        if a.startswith("pool"):
            return "prompt\npool"
        if a.startswith("full_model"):
            return "whole\nViT-Tiny"
        n = a.split("N=")[-1]
        kind = "1 image per\nciphertext" if "1 image" in a else "21 images per\nciphertext"
        return f"image features\n{kind}\nN={n}"
    names = [short(r["approach"]) for r in rows]
    mb = [r["upload_bytes"] / 1024 ** 2 for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2ca02c"] + ["#7f7f7f"] * (len(rows) - 1)
    ax.bar(range(len(rows)), mb, color=colors)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)), names, fontsize=8)
    ax.set_ylabel("MB per client per round (log)")
    ax.set_title("Encrypted upload: prompt pool vs alternatives")
    for i, v in enumerate(mb):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    jobs = [("crypto_results.json", fig_R, "fig_R_matrix.png"),
            ("crypto_results.json", fig_crypto, "fig_crypto.png"),
            ("sensitivity_results.json", fig_sensitivity, "fig_sensitivity.png"),
            ("attack_results.json", fig_attack, "fig_attack.png"),
            ("comm_compare.json", fig_comm, "fig_comm.png")]
    for fname, fn, png in jobs:
        got = load(args.results, fname)
        if got is None:
            print(f"  skipped {png}: no {fname}")
            continue
        data, path = got
        fn(data, os.path.join(args.out, png))
        print(f"  {png}  <- {path}")


if __name__ == "__main__":
    main()
