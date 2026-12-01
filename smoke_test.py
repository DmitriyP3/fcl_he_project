#!/usr/bin/env python3
"""Quick end-to-end check of the whole pipeline on small synthetic features.

Writes only to data/_smoke/ and results/_smoke/. Steps that need torch/timm
or a sample image are skipped when those are not available.

    python smoke_test.py
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
D, R = "data/_smoke", "results/_smoke"
SAMPLE_IMAGE = "data/internet_samples/PBNeutrophil/PBNeutrophil.jpg"
HAS_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "timm", "medmnist"))

STEPS = [
    ("synthetic features (primary)",
     [PY, "scripts/prepare_features.py", "--federation", "primary", "--mode", "synthetic",
      "--n_train", "900", "--n_test", "300", "--out", f"{D}/features_primary.npz"]),
    ("synthetic features (external)",
     [PY, "scripts/prepare_features.py", "--federation", "external", "--mode", "synthetic",
      "--n_train", "900", "--n_test", "300", "--out", f"{D}/features_external.npz"]),
    ("sanity checks", [PY, "scripts/verify.py"]),
]
COMMON = ["--features", f"{D}/features_primary.npz", "--rounds", "3", "--batches", "4"]
for name, extra in [
    ("single til", ["--scenario", "single", "--seeds", "1", "--out", R]),
    ("single cil + ckks", ["--scenario", "single", "--seeds", "1", "--protocol", "cil",
                           "--crypto", "ckks", "--out", R]),
    ("crypto", ["--scenario", "crypto", "--seeds", "1", "2", "--out", R]),
    ("sensitivity", ["--scenario", "sensitivity", "--seeds", "1",
                     "--amplify", "1", "10000", "1000000", "--out", R]),
    ("attack", ["--scenario", "attack", "--seeds", "1", "--targets", "80",
                "--warmup", "8", "--batches", "8", "--out", R]),
    ("defense", ["--scenario", "defense", "--seeds", "1", "--out", R]),
    ("external", ["--scenario", "external", "--seeds", "1",
                  "--features_external", f"{D}/features_external.npz", "--out", R]),
    ("temporal", ["--scenario", "temporal", "--seeds", "1", "--protocol", "cil", "--sigmas", "0", "5",
                  "--insider_sigmas", "0.1", "--n_perm", "5", "--out", R]),
    ("aggregation", ["--scenario", "aggregation", "--seeds", "1", "--protocol", "cil", "--out", R]),
    ("dpsgd", ["--scenario", "dpsgd", "--seeds", "1", "--protocol", "cil",
               "--dpsgd_eps", "8", "2", "--lr", "0.01", "--out", R]),
    ("attack + DP-SGD", ["--scenario", "attack", "--seeds", "1", "--targets", "40",
                         "--warmup", "4", "--lr", "0.01", "--dpsgd_z", "1.96", "--out", f"{R}/adp"]),
    ("temporal + DP-SGD", ["--scenario", "temporal", "--seeds", "1", "--protocol", "cil",
                           "--lr", "0.01", "--dpsgd_z", "1.96", "--sigmas", "0",
                           "--insider_sigmas", "0.1", "--n_perm", "5", "--out", f"{R}/tdp"]),
    ("temporal control", ["--scenario", "temporal", "--seeds", "1", "--protocol", "cil",
                          "--control", "--sigmas", "0", "5", "--insider_sigmas", "0.1",
                          "--n_perm", "5", "--out", f"{R}/ctrl"]),
]:
    STEPS.append((name, [PY, "experiments/run_experiment.py"] + COMMON + extra))
STEPS += [
    ("temporal: main vs control", [PY, "experiments/compare_temporal.py", "--main",
                                   f"{R}/temporal_observations.npz", "--control",
                                   f"{R}/ctrl/temporal_observations.npz", "--n_perm", "5"]),
    ("encryption cost", [PY, "experiments/comm_compare.py", "--out", f"{R}/comm_compare.json"]),
    ("figures", [PY, "scripts/plots.py", "--results", R, "--out", f"{R}/figures"]),
    ("system: train", [PY, "apps/system.py", "--model", f"{R}/system_model.npz",
                       "--results_dir", f"{R}/system", "train", "--rounds", "2",
                       "--features", f"{D}/features_primary.npz"]),
]
if HAS_TORCH and os.path.exists(os.path.join(ROOT, SAMPLE_IMAGE)):
    STEPS.append(("system: predict from an image",
                  [PY, "apps/system.py", "--model", f"{R}/system_model.npz",
                   "--results_dir", f"{R}/system", "predict", "--clinic", "blood",
                   "--image", SAMPLE_IMAGE, "--expected", "neutrophil"]))
STEPS += [
    ("server load test (short)", [PY, "experiments/bench_server.py", "--clients", "3", "5",
                                  "--reps", "3", "--micro-reps", "3", "--cpu-warmup", "1",
                                  "--out", f"{R}/bench_server"]),
    ("pool ablation", [PY, "experiments/ablation_pool.py", "--seeds", "1", "--rounds", "2",
                       "--batches", "3", "--lrs", "0.01", "--primary", f"{D}/features_primary.npz",
                       "--external", f"{D}/features_external.npz", "--out", f"{R}/ablation_pool"]),
    ("pool ablation, one specialty", [PY, "experiments/ablation_pool.py", "--part", "single", "--quick",
                                      "--seeds", "1", "--rounds", "2", "--batches", "3", "--lrs", "0.01",
                                      "--primary", f"{D}/features_primary.npz",
                                      "--external", f"{D}/features_external.npz",
                                      "--out", f"{R}/ablation_pool"]),
    ("method 2 (+ CKKS, threshold)", [PY, "experiments/run_analytic.py", "--quick", "--seeds", "1",
                                      "--primary", f"{D}/features_primary.npz",
                                      "--external", f"{D}/features_external.npz",
                                      "--out", f"{R}/analytic"]),
    ("clinic tool and method 2 tests", [PY, "-m", "pytest", "-q", "tests/test_clinic_tool.py",
                                        "tests/test_analytic.py", "tests/test_mhe.py"]),
]


def main():
    os.chdir(ROOT)
    os.makedirs(D, exist_ok=True)
    os.makedirs(R, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    failed = []
    t_all = time.time()
    for name, cmd in STEPS:
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env)
        ok = p.returncode == 0
        print(f"  [{'OK' if ok else 'FAILED':^6}] {name:<34} {time.time() - t:6.1f} s", flush=True)
        if not ok:
            failed.append(name)
            print("      " + (p.stderr or p.stdout).strip().replace("\n", "\n      ")[-1500:])
    print(f"\nTotal: {time.time() - t_all:.0f} s. "
          + ("All steps passed." if not failed else f"Failed: {', '.join(failed)}"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
