#!/usr/bin/env python3
"""Task leakage net of training drift: main run vs control run.

An attacker recovering the current task from the sequence of updates may simply
detect the training stage, since updates change over time even without a task
switch. The main run switches tasks (scenario temporal); the control run trains
every phase on the same task (temporal --control) with the same seeds. The
leakage attributable to the task is the per-sequence difference main - control.

Two p-values are reported. "p seq" treats every sequence (clinic x seed) as
independent and is optimistic, because the sequences of one seed come from one
run. "p seed" averages within each seed first and tests over seeds; conclusions
should be drawn from it.

    python experiments/compare_temporal.py --main results/temporal_cil/temporal_observations.npz \\
        --control results/temporal_cil_control/temporal_observations.npz
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.leakage import _unit, auc_score, paired_difference, sequence_excess  # noqa: E402


def jump_stat(F, w=3):
    """Largest window-to-window change relative to the typical change."""
    U = _unit(F)
    R = len(U)
    vals = []
    for r in range(w, R - w + 1):
        a = U[r - w:r].mean(0)
        b = U[r:r + w].mean(0)
        vals.append(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    vals = np.array(vals)
    return float(vals.max() / (np.median(vals) + 1e-12))


def jump_auc(main_seqs, ctrl_seqs, n_perm=2000, seed=0):
    """AUC of telling a clinic that switched tasks from one that did not, by jumps."""
    sm = np.array([jump_stat(F) for F in main_seqs])
    sc = np.array([jump_stat(F) for F in ctrl_seqs])
    sc_all = np.r_[sm, sc]
    y = np.r_[np.ones(len(sm)), np.zeros(len(sc))]
    auc = auc_score(sc_all, y)
    rng = np.random.default_rng(seed)
    null = np.array([auc_score(sc_all, rng.permutation(y)) for _ in range(n_perm)])
    p = (1 + int(np.sum(np.abs(null - 0.5) >= abs(auc - 0.5)))) / (1 + n_perm)
    return auc, p


def per_seed_means(d, n_runs):
    d = np.asarray(d, dtype=np.float64)
    k = len(d) // max(1, n_runs)
    if k < 1 or k * n_runs != len(d):
        return d
    return d.reshape(n_runs, k).mean(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--n_perm", type=int, default=50)
    ap.add_argument("--smooth", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    M = np.load(a.main, allow_pickle=True)["data"].item()
    C = np.load(a.control, allow_pickle=True)["data"].item()

    print("=" * 100)
    print(" TASK LEAKAGE = excess in the main run - excess in the control run (same seeds)")
    if a.smooth > 1:
        print(f" attackers average over {a.smooth} neighbouring rounds")
    print("=" * 100)
    print(f"{'observer':<58}{'attacker':<10}{'main':>9}{'control':>10}"
          f"{'difference [95% CI]':>26}{'p seq':>11}{'p seed':>12}")
    res = {}
    for name in M:
        if name not in C:
            continue
        res[name] = {}
        n_runs = min(len(M[name].get("FAA", [])), len(C[name].get("FAA", [])))
        for kind in ("weak", "strong"):
            em = sequence_excess(M[name][kind], M[name]["tasks"], seed=0,
                                 n_perm=a.n_perm, smooth=a.smooth)
            ec = sequence_excess(C[name][kind], C[name]["tasks"], seed=0,
                                 n_perm=a.n_perm, smooth=a.smooth)
            n = min(len(em), len(ec))
            mean, lo, hi, p = paired_difference(em[:n] - ec[:n])
            ds = per_seed_means(em[:n] - ec[:n], n_runs) if n_runs else em[:n] - ec[:n]
            mean_s, lo_s, hi_s, p_s = paired_difference(ds)
            star = "*" if p < 0.05 else " "
            star_s = "*" if p_s < 0.05 else " "
            res[name][kind] = {"main": float(em.mean()), "control": float(ec.mean()),
                               "diff": mean, "ci_lo": lo, "ci_hi": hi, "p": p, "n": int(n),
                               "ci_lo_seed": lo_s, "ci_hi_seed": hi_s, "p_seed": p_s,
                               "n_seeds": int(len(ds))}
            nm = name if kind == "weak" else ""
            print(f"{nm:<58}{kind:<10}{em.mean():>+9.3f}{ec.mean():>+10.3f}"
                  f"{mean:>+12.3f} [{lo:+.2f};{hi:+.2f}]{p:>10.3f}{star}{p_s:>11.3f}{star_s}")

    print("\n" + "=" * 100)
    print(" JUMP ATTACKER: tell a clinic that switched tasks from one that did not")
    print(" (AUC 0.5 = indistinguishable; two-sided permutation test)")
    print("=" * 100)
    print(f"{'observer':<58}{'weak AUC':>12}{'p':>8}{'strong AUC':>14}{'p':>8}")
    for name in M:
        if name not in C:
            continue
        aw, pw = jump_auc(M[name]["weak"], C[name]["weak"])
        as_, ps = jump_auc(M[name]["strong"], C[name]["strong"])
        res[name]["jump"] = {"weak_auc": aw, "weak_p": pw, "strong_auc": as_, "strong_p": ps}
        print(f"{name:<58}{aw:>12.3f}{pw:>7.3f}{'*' if pw < 0.05 else ' '}"
              f"{as_:>14.3f}{ps:>7.3f}{'*' if ps < 0.05 else ' '}")

    out = a.out or os.path.join(os.path.dirname(a.main), f"compare_temporal_smooth{a.smooth}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\n  saved: {out}")


if __name__ == "__main__":
    main()
