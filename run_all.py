#!/usr/bin/env python3
"""Run every experiment of the paper.

    0. Environment check and smoke test.
    1. Features are extracted again into data/_rebuild/ and compared with the
       working files data/features_*.npz (which are never overwritten).
    2. All experiments, in parallel: method 1 scenarios, the pool ablation,
       method 2 (run_analytic.py) and full L2P on the GPU (--skip-l2p to omit).
    3. Sanity checks, encryption cost, figures, the end-to-end system test and
       the aggregation-server load test.

    python run_all.py                  # full run (a few hours)
    python run_all.py --quick          # rehearsal in a few minutes (small sizes)
    python run_all.py --skip-features  # do not re-extract features

Results go to results/, logs to logs/, figures to figures/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from core.profile import PROFILE, SUFFIX, features_file  # noqa: E402  (FCL_PROFILE: v1 / v2 feature files)

PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
# One BLAS thread per CPU job: with small matrices the default thread pools of
# parallel jobs compete and slow the run down by an order of magnitude.
ENV_CPU = dict(ENV)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    ENV_CPU.setdefault(_v, "1")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def fmt_t(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


class Job:
    def __init__(self, name, cmd, log, after=(), gpu=False):
        self.name, self.cmd, self.log = name, cmd, log
        self.after, self.gpu = list(after), gpu
        self.proc = self.fh = None
        self.t0 = self.dt = None
        self.status = "waiting"          # waiting | running | OK | FAILED | skipped


def run_jobs(jobs, n_parallel):
    """Run jobs respecting dependencies: at most n_parallel CPU jobs plus one GPU job."""
    by_name = {j.name: j for j in jobs}
    last_beat = time.time()
    while True:
        running = [j for j in jobs if j.status == "running"]
        for j in running:
            rc = j.proc.poll()
            if rc is None:
                continue
            j.fh.close()
            j.dt = time.time() - j.t0
            j.status = "OK" if rc == 0 else "FAILED"
            print(f"  [{j.status:^7}] {j.name:<22} {fmt_t(j.dt):>8}   log: {j.log}", flush=True)
        running = [j for j in jobs if j.status == "running"]
        waiting = [j for j in jobs if j.status == "waiting"]
        if not running and not waiting:
            break
        for j in waiting:
            deps = [by_name[a] for a in j.after if a in by_name]
            if any(d.status in ("FAILED", "skipped") for d in deps):
                j.status = "skipped"
                print(f"  [skipped] {j.name}: a prerequisite failed", flush=True)
                continue
            if any(d.status != "OK" for d in deps):
                continue
            running = [r for r in jobs if r.status == "running"]
            if j.gpu:
                if any(r.gpu for r in running):
                    continue
            elif sum(not r.gpu for r in running) >= n_parallel:
                continue
            os.makedirs(os.path.dirname(os.path.abspath(j.log)), exist_ok=True)
            j.fh = open(j.log, "w", encoding="utf-8")
            j.proc = subprocess.Popen(j.cmd, cwd=ROOT, env=ENV if j.gpu else ENV_CPU,
                                      stdout=j.fh, stderr=subprocess.STDOUT)
            j.t0, j.status = time.time(), "running"
            print(f"  [ start ] {j.name}", flush=True)
        if time.time() - last_beat > 120:
            names = ", ".join(f"{j.name} ({fmt_t(time.time() - j.t0)})"
                              for j in jobs if j.status == "running")
            done = sum(j.status == "OK" for j in jobs)
            print(f"  ... {done}/{len(jobs)} done; running: {names}", flush=True)
            last_beat = time.time()
        time.sleep(1)
    return jobs


def run_step(name, cmd, log):
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    status = "OK" if rc == 0 else "FAILED"
    print(f"  [{status:^7}] {name:<22} {fmt_t(time.time() - t0):>8}   log: {log}", flush=True)
    return rc == 0


def compare_features(pairs, out_json):
    """Compare re-extracted features with the working files."""
    report = []
    for work, rebuilt in pairs:
        item = {"work": work, "rebuilt": rebuilt}
        if not (os.path.exists(work) and os.path.exists(rebuilt)):
            item["status"] = "missing file"
            report.append(item)
            continue
        a, b = np.load(work, allow_pickle=True), np.load(rebuilt, allow_pickle=True)
        arrays = []
        same_keys = sorted(a.files) == sorted(b.files)
        for k in sorted(set(a.files) & set(b.files)):
            x, y = a[k], b[k]
            rec = {"key": k, "shape": list(x.shape), "shape_equal": x.shape == y.shape}
            if x.dtype.kind in "fc" and x.shape == y.shape:
                rec["max_abs_diff"] = float(np.abs(x.astype(np.float64) - y).max()) if x.size else 0.0
                rec["bitwise_equal"] = bool(np.array_equal(x, y))
            else:
                rec["bitwise_equal"] = bool(x.shape == y.shape and np.array_equal(x, y))
            arrays.append(rec)
        item["same_keys"] = same_keys
        item["arrays"] = arrays
        item["all_bitwise_equal"] = same_keys and all(r["bitwise_equal"] for r in arrays)
        diffs = [r.get("max_abs_diff", 0.0) for r in arrays]
        item["max_abs_diff"] = float(max(diffs)) if diffs else 0.0
        labels_ok = all(r["bitwise_equal"] for r in arrays if not r["key"].endswith(("Xtr", "Xte")))
        item["labels_equal"] = labels_ok
        item["status"] = ("bitwise identical" if item["all_bitwise_equal"] else
                          "equal within float32" if labels_ok and item["max_abs_diff"] < 1e-4
                          else "DIFFERENT")
        report.append(item)
        print(f"    {os.path.basename(work):<24} {item['status']}"
              f" (max diff {item['max_abs_diff']:.1e})", flush=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "pairs": report},
                  f, indent=2, ensure_ascii=False)
    return report


def cohort_root_default():
    p = os.path.join(ROOT, "data", "external", "crc_val_he_7k")
    if os.path.isdir(p) and any(os.scandir(p)):
        return "data/external"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=3, help="parallel CPU jobs")
    ap.add_argument("--skip-features", action="store_true", help="do not re-extract features")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--keep-deep-prompts", action="store_true",
                    help="do not delete results/deep_prompts: finished runs are skipped")
    ap.add_argument("--skip-l2p", action="store_true",
                    help="omit full L2P (needs a GPU and MedMNIST images)")
    ap.add_argument("--cohort_root", default=None, help="folder with the native-resolution cohorts")
    ap.add_argument("--quick", action="store_true",
                    help="rehearsal: 2 seeds, few rounds; results in results/_quick")
    args = ap.parse_args()
    os.chdir(ROOT)
    t_start = time.time()

    q = args.quick
    RES = "results/_quick" if q else "results"
    LOG = "results/_quick/logs" if q else "logs"
    FIG = "results/_quick/figures" if q else "figures"
    os.makedirs(RES, exist_ok=True)
    os.makedirs(LOG, exist_ok=True)
    with open(os.path.join(RES, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_start)),
                   "quick": q, "argv": sys.argv[1:], "python": sys.version.split()[0],
                   "numpy": np.__version__}, f, indent=2)

    def log(name):
        return os.path.join(LOG, f"logs_{name}.txt")

    def seeds(n):
        return [str(s) for s in range(1, (2 if q else n) + 1)]

    def rounds(r):
        return ["--rounds", "4" if q else str(r)]

    targets = ["--targets", "80" if q else "400"]

    print("=" * 78)
    print(" FULL RUN" + ("  [QUICK MODE: small sizes, not for reporting]" if q else ""))
    print(f" started {time.strftime('%Y-%m-%d %H:%M:%S')}, {args.jobs} parallel CPU jobs")
    print("=" * 78)

    print("\n[0] Environment")
    run_step("check_setup", [PY, "scripts/check_setup.py"], log("check_setup"))
    if not args.skip_smoke and not q:
        if not run_step("smoke_test", [PY, "smoke_test.py"], log("smoke_test")):
            raise SystemExit("smoke_test failed; see its log.")
    if not run_step("build_mhe", [PY, "scripts/build_mhe.py"], log("build_mhe")):
        print("  threshold CKKS unavailable: part T of method 2 will be skipped")

    jobs = []
    work = {fed: features_file(fed) for fed in ("primary", "external", "cohort")}
    croot = args.cohort_root or cohort_root_default()
    feat_after = {}
    compare_pairs = []
    prev = None
    for fed in ["primary", "external", "cohort"]:
        missing = not os.path.exists(work[fed])
        if (args.skip_features or q) and not missing:
            continue
        if fed == "cohort" and croot is None:
            print("  native-resolution cohorts not found; that step is skipped")
            continue
        target = work[fed] if missing else f"data/_rebuild/features_{fed}{SUFFIX}.npz"
        if fed == "cohort":
            cmd = [PY, "scripts/prepare_external_cohort.py", "--root", croot, "--out", target]
        else:
            cmd = [PY, "scripts/prepare_features.py", "--federation", fed,
                   "--mode", "real", "--out", target]
        name = f"features_{fed}"
        jobs.append(Job(name, cmd, log(name), after=[prev] if prev else [], gpu=True))
        prev = name
        if missing:
            feat_after[fed] = name
        else:
            compare_pairs.append((work[fed], target))

    FULL = None
    if not q and not os.path.exists(features_file("primary_full")):
        FULL = "features_full"
        jobs.append(Job(FULL, [PY, "scripts/prepare_features.py", "--federation", "primary",
                               "--mode", "real", "--n_train", "100000", "--n_test", "10000",
                               "--out", features_file("primary_full")],
                        log(FULL), after=[prev] if prev else [], gpu=True))

    INDEP = None
    if (not q and os.path.isdir("data/independent") and any(os.scandir("data/independent"))
            and not (args.skip_features and os.path.exists(features_file("independent")))):
        INDEP = "features_independent"
        jobs.append(Job(INDEP, [PY, "scripts/prepare_independent.py"], log(INDEP),
                        after=[FULL or prev] if (FULL or prev) else [], gpu=True))

    def exp(name, extra, deps=()):
        cmd = [PY, "experiments/run_experiment.py"] + extra + ["--out", f"{RES}/{name}"]
        jobs.append(Job(name, cmd, log(name), after=[d for d in deps if d]))

    P = feat_after.get("primary")
    E = feat_after.get("external")
    C = feat_after.get("cohort")
    exp("crypto_til15", ["--scenario", "crypto", "--protocol", "til", "--seeds", *seeds(15),
                         "--tasks", "3", *rounds(15)], [P])
    exp("crypto_cil15", ["--scenario", "crypto", "--protocol", "cil", "--seeds", *seeds(15),
                         "--tasks", "3", *rounds(15)], [P])
    exp("sensitivity", ["--scenario", "sensitivity", "--protocol", "cil", "--seeds", *seeds(15),
                        "--tasks", "3", *rounds(15)]
        + (["--amplify", "1", "1000", "1000000"] if q else []), [P])
    exp("external_cil", ["--scenario", "external", "--protocol", "cil", "--seeds", *seeds(10),
                         "--tasks", "3", *rounds(15)], [P, E])
    if os.path.exists(work["cohort"]) or C:
        exp("cohort_cil", ["--scenario", "external", "--protocol", "cil", "--seeds", *seeds(10),
                           "--tasks", "3", *rounds(15),
                           "--features_external", work["cohort"]], [P, C])
    exp("crypto_cil_t5", ["--scenario", "crypto", "--protocol", "cil", "--seeds", *seeds(10),
                          "--tasks", "5", *rounds(12)], [P])
    exp("attack", ["--scenario", "attack", "--seeds", *seeds(5), *targets,
                   "--attack_batch", "8"], [P])
    exp("attack_b1", ["--scenario", "attack", "--seeds", *seeds(3), *targets,
                      "--attack_batch", "1"], [P])
    exp("attack_b32", ["--scenario", "attack", "--seeds", *seeds(3), *targets,
                       "--attack_batch", "32"], [P])
    exp("defense_cil", ["--scenario", "defense", "--protocol", "cil", "--seeds", *seeds(5),
                        "--tasks", "3", *rounds(15)], [P])

    Z4 = "1.96"     # noise multiplier for eps <= 4 with these settings
    exp("dpsgd", ["--scenario", "dpsgd", "--protocol", "cil", "--seeds", *seeds(10),
                  "--tasks", "3", *rounds(15), "--lr", "0.01"]
        + (["--dpsgd_eps", "8", "2"] if q else []), [P])
    nperm = ["--n_perm", "5" if q else "30"]
    temporal_sets = [
        ("temporal_cil", "0.001", [] if not q else ["--sigmas", "0", "5", "--insider_sigmas", "0.1"]),
        ("temporal_lr01", "0.01", ["--sigmas", "0", "--insider_sigmas", "0.1"]),
        ("temporal_dp4", "0.01", ["--sigmas", "0", "--insider_sigmas", "0.1", "--dpsgd_z", Z4]),
    ]
    for name, lr, extra in temporal_sets:
        base = ["--scenario", "temporal", "--protocol", "cil", "--seeds", *seeds(10), "--tasks", "3",
                *rounds(15), "--batch", "64", "--batches", "10", "--lr", lr, *nperm] + extra
        exp(name, base, [P])
        exp(f"{name}_control", base + ["--control"], [P])
        tag = name.replace("temporal_", "")
        for sm in ([0] if q else [0, 5]):
            cname = f"compare_{tag}_smooth{sm}"
            cmd = [PY, "experiments/compare_temporal.py",
                   "--main", f"{RES}/{name}/temporal_observations.npz",
                   "--control", f"{RES}/{name}_control/temporal_observations.npz",
                   "--n_perm", "5" if q else "50", "--smooth", str(sm)]
            jobs.append(Job(cname, cmd, log(cname), after=[name, f"{name}_control"]))
    exp("attack_lr01", ["--scenario", "attack", "--seeds", *seeds(5), *targets,
                        "--attack_batch", "8", "--lr", "0.01"], [P])
    exp("attack_dp4", ["--scenario", "attack", "--seeds", *seeds(5), *targets,
                       "--attack_batch", "8", "--lr", "0.01", "--dpsgd_z", Z4], [P])

    sd = seeds(10)
    quick_ab = ["--rounds", "3", "--batches", "4", "--lrs", "0.01"] if q else []
    jobs.append(Job("ablation_pool", [PY, "experiments/ablation_pool.py", "--seeds", *sd,
                                      "--out", f"{RES}/ablation_pool"] + quick_ab,
                    log("ablation_pool"), after=[d for d in (P, E) if d]))
    jobs.append(Job("ablation_single", [PY, "experiments/ablation_pool.py", "--part", "single",
                                        "--seeds", *sd, "--out", f"{RES}/ablation_pool"] + quick_ab
                    + (["--quick"] if q else []),
                    log("ablation_single"), after=[d for d in (P, E) if d]))
    jobs.append(Job("analytic", [PY, "experiments/run_analytic.py", "--seeds", *sd,
                                 "--out", f"{RES}/analytic"] + (["--quick"] if q else [])
                    + (["--dp-proj", "64"] if PROFILE == "v2" else []),
                    log("analytic"), after=[d for d in (P, E, FULL, INDEP) if d]))
    if not args.skip_l2p:
        l2p = [PY, "experiments/l2p_real.py", "--out", f"{RES}/l2p_real/l2p_real.json", "--fresh"]
        l2p += (["--seeds", "1", "--rounds", "2", "--setups", "specialties", "--lrs", "0.01"] if q
                else ["--seeds", "1", "2", "3", "4", "5"])
        jobs.append(Job("l2p_real", l2p, log("l2p_real"), after=[P] if P else [], gpu=True))
        jobs.append(Job("l2p_hybrid",
                        [PY, "experiments/l2p_real.py", "--out", f"{RES}/l2p_real/l2p_real.json",
                         "--hybrid", "--modes", "fed", "local"]
                        + (["--seeds", "1", "--rounds", "2", "--setups", "path_n150_noniid",
                            "--lrs", "0.01"] if q else ["--seeds", "1", "2", "3", "4", "5"]),
                        log("l2p_hybrid"), after=["l2p_real"], gpu=True))
        jobs.append(Job("l2p_classifiers",
                        [PY, "experiments/l2p_real.py", "--classifiers",
                         "--out", f"{RES}/l2p_real/l2p_classifiers.json", "--fresh"]
                        + (["--seeds", "1", "--rounds", "2", "--setups", "path_n150_noniid",
                            "--lrs", "0.01"] if q else ["--seeds", "1", "2", "3", "4", "5"]),
                        log("l2p_classifiers"), after=["l2p_hybrid"], gpu=True))
        jobs.append(Job("l2p_aligned",
                        [PY, "experiments/l2p_real.py", "--aligned", "--lrs", "0.01",
                         "--out", f"{RES}/l2p_real/l2p_aligned.json", "--fresh"]
                        + (["--seeds", "1", "--rounds", "2", "--setups", "path_n150_noniid",
                            "--slow", "0.1"] if q else ["--seeds", "1", "2", "3", "4", "5"]),
                        log("l2p_aligned"), after=["l2p_classifiers"], gpu=True))
        if not q:
            jobs.append(Job("l2p_real_ckks",
                            [PY, "experiments/l2p_real.py", "--out", f"{RES}/l2p_real/l2p_real.json",
                             "--seeds", "1", "--setups", "path_n150_noniid", "--modes", "fed",
                             "--lrs", "0.01", "--crypto", "ckks"],
                            log("l2p_real_ckks"), after=["l2p_aligned"], gpu=True))
        # Method 1 with deep prompts (new images of all classes in every task). A pilot with
        # seed 0 chooses the learning rate, the head initialisation and the number of rounds on
        # validation images; the reported runs use other seeds. With --keep-deep-prompts finished runs are kept.
        dp_dir = f"{RES}/deep_prompts"
        fresh = [] if args.keep_deep_prompts else ["--fresh"]
        prev = "l2p_real_ckks" if not q else "l2p_aligned"
        med = ["blood", "path", "organ", "derma", "tissue"]
        main_sets = [f"{d}_{r}" for r in ("n1000", "n150_noniid") for d in med]
        indep = [f"{d}_{r}" for r in ("n1000", "n150_noniid") for d in ("kather", "malaria")]
        have_indep = os.path.isdir(os.path.join(ROOT, "data", "independent"))
        pilot = [PY, "experiments/deep_prompts.py", "--seeds", "0", "--out", f"{dp_dir}/pilot.json"]
        run = [PY, "experiments/deep_prompts.py", "--pilot", f"{dp_dir}/pilot.json",
               "--out", f"{dp_dir}/deep_prompts.json"]
        sc = ["--dump", f"{dp_dir}/scores"]          # per-image scores for the hybrid rule (hybrid_rules.py)
        have_mc = all(os.path.isdir(os.path.join(ROOT, "data", "multicentre", x)) for x in ("pbc", "raabin"))
        s5, s10 = ["1", "2", "3", "4", "5"], [str(i) for i in range(1, 11)]
        if q:
            qs = ["--rounds", "2", "--setups", "blood_n150_noniid"]
            dp_jobs = [
                ("dp_pilot", pilot + ["--lrs", "0.003", "0.01", "--modes", "fed"] + qs + fresh),
                ("dp_pilot_lora", pilot + ["--lrs", "0.003", "--modes", "fed", "--kinds", "lora"] + qs),
                ("dp_main", run + ["--seeds", "1", "--kinds", "deep", "lora"] + qs + fresh),
                ("dp_privacy", [PY, "experiments/prompt_privacy.py", "--pilot", f"{dp_dir}/pilot.json",
                                "--seeds", "1", "--setups", "blood_n150_noniid", "--rounds", "2",
                                "--targets", "6", "--eps", "8", "--out", f"{dp_dir}/privacy.json"] + fresh),
            ]
        else:
            grid = ["--lrs", "0.001", "0.003", "0.01"]
            dp_jobs = [
                ("dp_pilot", pilot + grid + ["--modes", "fed"] + fresh),
                ("dp_pilot_lda", pilot + grid + ["--modes", "fed", "--init", "lda"]),
                ("dp_pilot_local", pilot + grid + ["--modes", "local"]),
                ("dp_pilot_r3", pilot + grid + ["--modes", "fed", "local", "--rounds", "3"]),
                ("dp_pilot_r5", pilot + grid + ["--modes", "fed", "local", "--rounds", "5"]),
                ("dp_pilot_lora", pilot + grid + ["--modes", "fed", "--kinds", "lora"]),
                ("dp_pilot_full", pilot + ["--lrs", "0.0001", "0.0003", "0.001", "--modes", "fed", "--kinds", "full"]),
                # development seed 0: the hybrid rule was chosen on it (results/deep_prompts/hybrid_rule_choice.json)
                ("dp_dev0", [PY, "experiments/deep_prompts.py", "--pilot", f"{dp_dir}/pilot.json", "--seeds", "0",
                             "--modes", "fed", "--setups", *main_sets, *[f"{d}_n400" for d in med],
                             *(indep if have_indep else []), "--out", f"{dp_dir}/dev_seed0.json"] + sc),
                ("dp_main", run + ["--seeds", *s10, "--modes", "fed", "--setups", *main_sets] + sc + fresh),
                ("dp_local_joint", run + ["--seeds", *s5, "--modes", "local", "joint", "--setups", *main_sets]),
                ("dp_n400", run + ["--seeds", *s5, "--modes", "fed", "--setups", *[f"{d}_n400" for d in med]] + sc),
                ("dp_lora", run + ["--seeds", *s10, "--modes", "fed", "--kinds", "lora", "--setups", *main_sets]),
                ("dp_full", run + ["--seeds", *s10, "--modes", "fed", "--kinds", "full", "--setups", *main_sets]),
                ("dp_pool", run + ["--seeds", *s5, "--modes", "fed", "local", "--kinds", "pool", "--setups",
                                   "blood_n1000", "path_n1000", "blood_n150_noniid", "path_n150_noniid"]),
            ]
            dp_jobs += [(f"dp_rounds{r}", run + ["--seeds", *s5, "--modes", "fed", "--rounds", str(r),
                                                 "--setups", *main_sets] + sc) for r in (3, 5)]
            if have_indep:
                dp_jobs += [
                    ("dp_indep", run + ["--seeds", *s10, "--modes", "fed", "--setups", *indep] + sc),
                    ("dp_indep_lj", run + ["--seeds", *s5, "--modes", "local", "joint", "--setups", *indep]),
                    ("dp_indep_base", run + ["--seeds", "1", "2", "3", "--modes", "fed", "--kinds", "lora", "full",
                                             "--setups", *indep])]
            dp_jobs += [
                ("dp_ckks", run + ["--seeds", "1", "--modes", "fed", "--setups", "blood_n1000", "--crypto", "ckks"]),
                ("dp_threshold", run + ["--seeds", "1", "--modes", "fed", "--setups", "blood_n1000",
                                        "--crypto", "threshold"]),
                ("dp_lora_ckks", run + ["--seeds", "1", "--modes", "fed", "--kinds", "lora", "--setups",
                                        "blood_n1000", "--crypto", "ckks"]),
                ("dp_privacy", [PY, "experiments/prompt_privacy.py", "--pilot", f"{dp_dir}/pilot.json",
                                "--seeds", "1", "2", "3", "--eps", "8", "3",
                                "--out", f"{dp_dir}/privacy.json"] + fresh),
            ]
            if have_mc:              # two institutions (experiments/multicentre.py)
                mc = [f"{f}{w}_{r}" for f in ("blood2c", "histo2c") for w in ("AB", "A", "B")
                      for r in ("n1000", "n150_noniid")]
                ab = [x for x in mc if "AB_" in x]
                mrun = [PY, "experiments/deep_prompts.py", "--pilot", f"{dp_dir}/pilot.json",
                        "--out", f"{dp_dir}/multicentre.json"]
                dp_jobs += [
                    ("dp_mc_main", mrun + ["--seeds", *s10, "--modes", "fed", "--setups", *mc] + sc + fresh),
                    ("dp_mc_local", mrun + ["--seeds", *s5, "--modes", "local", "--setups", *ab]),
                    ("dp_mc_lora", mrun + ["--seeds", *s5, "--modes", "fed", "--kinds", "lora", "--setups", *ab])]
        for name, cmd in dp_jobs:
            jobs.append(Job(name, cmd, log(name), after=[prev], gpu=True))
            prev = name
        if not q:                    # the hybrid rule fixed on the development seed, applied to every run
            jobs.append(Job("dp_rules_dev0", [PY, "experiments/hybrid_rules.py", "--pattern", "seed_0",
                                              "--out", f"{dp_dir}/hybrid_rules_dev0.json"], log("dp_rules_dev0"),
                            after=[prev]))
            jobs.append(Job("dp_rules", [PY, "experiments/hybrid_rules.py", "--out", f"{dp_dir}/hybrid_rules.json"],
                            log("dp_rules"), after=[prev]))
            # confirmatory runs (the numbers of the paper): fixed protocol, new seeds 11-20, test images
            # never used during development, threshold CKKS with signed updates (local/paper/queue_confirm.sh)
            cdp = [PY, "experiments/deep_prompts.py", "--pilot", f"{dp_dir}/pilot.json", "--test-set", "confirm",
                   "--val-by-group"]
            csc = ["--dump", f"{dp_dir}/scores_confirm"]
            c10, c5 = [str(i) for i in range(11, 21)], [str(i) for i in range(11, 16)]
            out_c, out_m, out_p = (["--out", f"{dp_dir}/{n}"] for n in ("confirm.json", "confirm_mc.json",
                                                                      "confirm_plain.json"))
            thr = ["--modes", "fed", "--crypto", "threshold"]
            mc_ab = [f"{f}AB_{r}" for f in ("blood2c", "histo2c") for r in ("n1000", "n150_noniid")]
            mc_one = [f"{f}{w}_{r}" for f in ("blood2c", "histo2c") for w in ("A", "B")
                      for r in ("n1000", "n150_noniid")]
            n400 = [f"{d}_n400" for d in med]
            cf_jobs = [("cf_main", cdp + ["--seeds", *c10] + thr + ["--setups", *main_sets] + out_c + csc)]
            if have_mc:
                cf_jobs += [("cf_mcab", cdp + ["--seeds", *c10] + thr + ["--setups", *mc_ab] + out_m + csc)]
            if have_indep:
                cf_jobs += [("cf_indep", cdp + ["--seeds", *c10] + thr + ["--setups", *indep] + out_c + csc)]
            cf_jobs += [("cf_lora", cdp + ["--seeds", *c10] + thr + ["--kinds", "lora", "--setups", *main_sets]
                         + out_c + csc)]
            if have_mc:
                cf_jobs += [("cf_mclora", cdp + ["--seeds", *c10] + thr + ["--kinds", "lora", "--setups", *mc_ab]
                             + out_m + csc)]
            cf_jobs += [("cf_plain", cdp + ["--seeds", *c10, "--modes", "fed", "--setups", *main_sets] + out_p + csc),
                        ("cf_n400", cdp + ["--seeds", *c5] + thr + ["--setups", *n400] + out_c + csc)]
            if have_mc:
                cf_jobs += [("cf_mcone", cdp + ["--seeds", *c5] + thr + ["--setups", *mc_one] + out_m + csc)]
            cf_jobs += [("cf_full", cdp + ["--seeds", *c10, "--modes", "fed", "--kinds", "full", "--setups", *main_sets]
                         + out_p),
                        ("cf_lj", cdp + ["--seeds", *c5, "--modes", "local", "joint", "--setups", *main_sets,
                                         *(indep if have_indep else [])] + out_p)]
            if have_mc:
                cf_jobs += [("cf_mclocal", cdp + ["--seeds", *c5, "--modes", "local", "--setups", *mc_ab] + out_p)]
            cf_jobs += [(f"cf_r{r}", cdp + ["--seeds", *c5, "--modes", "fed", "--rounds", str(r), "--setups",
                                            *main_sets] + out_p + csc) for r in (3, 5)]
            cf_jobs += [("cf_pool", cdp + ["--seeds", *c5, "--modes", "fed", "local", "--kinds", "pool", "--setups",
                                           "blood_n1000", "path_n1000", "blood_n150_noniid", "path_n150_noniid"]
                         + out_p)]
            # membership inference with random inclusion (local/paper/queue_privacy.sh)
            cf_jobs += [("cf_privacy", [PY, "experiments/prompt_privacy.py", "--pilot", f"{dp_dir}/pilot.json",
                                        "--test-set", "confirm", "--seeds", *c5, "--eps", "8", "3", "--setups",
                                        "blood_n1000", "path_n1000", "blood_n150_noniid", "path_n150_noniid",
                                        "--out", f"{dp_dir}/privacy_confirm.json"])]
            for name, cmd in cf_jobs:
                jobs.append(Job(name, cmd, log(name), after=[prev], gpu=True))
                prev = name
    no_plots = ("ablation_pool", "ablation_single", "analytic", "features_full", "features_independent")
    no_plots += tuple(j.name for j in jobs if j.name.startswith(("l2p_", "dp_")))

    print(f"\n[1-2] Features and experiments: {len(jobs)} jobs (logs are written as they run)")
    run_jobs(jobs, args.jobs)

    if compare_pairs:
        print("\n[1] Re-extracted features vs working files")
        compare_features(compare_pairs, f"{RES}/features_check.json")

    print("\n[3] Checks, encryption cost, figures")
    run_step("verify", [PY, "scripts/verify.py"], log("verify"))
    run_step("comm_compare", [PY, "experiments/comm_compare.py", "--out", f"{RES}/comm/comm_compare.json"],
             log("comm_compare"))
    if not q:
        for fed in ["primary", "external"]:
            run_step(f"samples_{fed}", [PY, "scripts/show_samples.py", "--federation", fed,
                                        "--size", "28", "--out", FIG], log(f"samples_{fed}"))
    plot_dirs = [j.name for j in jobs if j.status == "OK"
                 and not j.name.startswith(("features", "compare_")) and j.name not in no_plots]
    ok_plots = True
    for d in plot_dirs + ["comm"]:
        p = subprocess.run([PY, "scripts/plots.py", "--results", f"{RES}/{d}", "--out", f"{FIG}/{d}"],
                           cwd=ROOT, env=ENV, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        ok_plots &= p.returncode == 0
    print(f"  [{'OK' if ok_plots else 'FAILED':^7}] figures                -> {FIG}/")

    if not q:
        print("\n[3b] End-to-end system: training, saved model, diagnosis from images")
        if run_step("system_train", [PY, "apps/system.py", "train"], log("system_train")):
            run_step("system_selftest", [PY, "apps/system.py", "selftest"], log("system_selftest"))
            if croot:
                run_step("system_evaluate_path",
                         [PY, "apps/system.py", "evaluate", "--clinic", "path", "--folder",
                          os.path.join(croot, "crc_val_he_7k"), "--limit", "100", "--tag", "crc_val_he_7k"],
                         log("system_evaluate_path"))
                run_step("system_evaluate_pneumonia",
                         [PY, "apps/system.py", "evaluate", "--clinic", "pneumonia", "--folder",
                          os.path.join(croot, "covid_radiography"), "--limit", "300",
                          "--tag", "covid_radiography"], log("system_evaluate_pneumonia"))
            run_step("system_internet", [PY, "apps/system.py", "internet"], log("system_internet"))
        # last and alone, so that parallel jobs do not distort the timings
        print("\n[3c] Aggregation server load test")
        run_step("bench_server", [PY, "experiments/bench_server.py", "--out", f"{RES}/bench_server"],
                 log("bench_server"))

    failed = [j.name for j in jobs if j.status != "OK"]
    info_path = os.path.join(RES, "run_info.json")
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), failed=failed, logs=LOG, figures=FIG)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\n" + "=" * 78)
    print(f" DONE in {fmt_t(time.time() - t_start)}.  Results: {RES}/")
    print(" All jobs succeeded." if not failed else f" FAILED: {', '.join(failed)}")
    print("=" * 78)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
