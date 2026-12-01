#!/usr/bin/env python3
"""Method 2: analytic FCL on encrypted statistics (core/analytic.py).

Parts (--parts):
    A  clinics of different specialties: local vs federated
    B  clinics of one specialty: local vs federated, plaintext vs CKKS (+ cost, D)
    C  cost of a formal DP guarantee (noise on the statistics before encryption)
    E  number of clinics: gain from the exchange, participant attack, DP cost
    F  CKKS error amplified k times
    G  membership inference by a participating clinic
    H  five tasks and sensitivity to lambda
    L  classifiers on the same data: ridge and LDA from the encrypted sums against
       the gradient-trained head with and without classifier alignment
    R  part L with tuned competitors: the aligned head over a grid (best on test), ridge with
       lambda by held-out images
    S  large scale: tens of clinics on the full training set (if the file exists)
    T  threshold CKKS: every clinic holds a key share (if mhe is built)

    python experiments/run_analytic.py
    python experiments/run_analytic.py --seeds 1 2 --parts A B

Writes results/analytic/analytic_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# The matrices are small (192 x 192): multithreaded BLAS only adds synchronisation
# overhead and slows parallel runs dramatically. Results do not depend on it.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.align import run_aligned_fcl  # noqa: E402
from core.analytic import build_single_specialty, membership_attack, run_analytic_fcl  # noqa: E402
from core.config import ExperimentConfig, TrainConfig  # noqa: E402
from core.data import build_federation, load_features  # noqa: E402
from core.profile import features_file  # noqa: E402

SINGLE = [("almaty_pathmnist", "primary"), ("karaganda_bloodmnist", "primary"),
          ("clinic_organ", "external"), ("clinic_derma", "external"),
          ("clinic_tissue", "external"),
          # native-resolution images; not independent of MedMNIST
          ("clinic_histology_ext", "cohort"), ("clinic_xray_ext", "cohort"),
          # independent datasets, train/test split by patient or slide
          ("indep_kather2016", "independent"), ("indep_malaria", "independent")]
REGIMES = [(1000, None), (150, None), (150, 0.3)]
LAM_GRID = (0.01, 0.1, 1.0)     # ridge strengths a clinic may choose on its own held-out images
SIZES = {"big": 1000, "small": 150, "clinics": (3, 5, 10, 18), "mia": (30, 150, 500, 900),
         "eps": (None, 8.0, 4.0, 2.0, 1.0), "ks": (1.0, 10.0, 100.0, 1e3, 1e4)}
SCALE = [("almaty_pathmnist", 10, 1000), ("almaty_pathmnist", 30, 1000),
         ("almaty_pathmnist", 80, 1000), ("almaty_pathmnist", 29, 3000),
         ("karaganda_bloodmnist", 10, 1000)]


def _cfg(seed, tasks, crypto="plaintext", feats=None, k=1.0):
    cfg = ExperimentConfig(seed=seed, n_tasks=tasks, protocol="cil",
                           crypto_mode=crypto, features_path=feats or features_file("primary"))
    cfg.ckks.error_amplify = k
    return cfg


def _ms(rs, key):
    v = np.array([r[key] for r in rs], dtype=np.float64)
    return float(v.mean()), float(v.std())


def _slim(r):
    return {k: v for k, v in r.items() if k != "W_final"}


def _wdiff(a, b):
    return max(float(np.abs(x - y).max()) for x, y in zip(a["W_final"], b["W_final"]))


def part_A(args, paths, out):
    print("\n=== A. Clinics of different specialties (cil) ===")
    for tag, path in paths.items():
        if tag in ("cohort", "independent"):
            continue
        for mode in ("local", "fed"):
            rs = []
            for s in args.seeds:
                cfg = _cfg(s, args.tasks, feats=path)
                cd = build_federation(cfg, verbose=False)
                rs.append(_slim(run_analytic_fcl(cfg, cd, mode=mode, lam=args.lam,
                                                 label_space="disjoint")))
            f, fs = _ms(rs, "FAA")
            g, gs = _ms(rs, "Forgetting")
            out["A"].append({"federation": tag, "mode": mode, "FAA": f, "FAA_std": fs,
                             "Forgetting": g, "Forgetting_std": gs, "n_seeds": len(rs)})
            print(f"  {tag:9s} {mode:6s} FAA {f:.4f} ± {fs:.4f}   forgetting {g:.4f} ± {gs:.4f}")


def part_B(args, paths, out):
    print("\n=== B. Clinics of one specialty: local / federated / federated + CKKS ===")
    for name, tag in SINGLE:
        if tag not in paths:
            continue
        n_have = len(load_features(paths[tag])[f"{name}_ytr"])
        for n_per, alpha in REGIMES:
            if 3 * n_per > n_have:
                n_per = (n_have // 3) // 50 * 50
            row = {"dataset": name, "n_per_clinic": n_per, "alpha": alpha}
            runs = {"local": [], "fed": [], "ckks": []}
            w_diff, same = 0.0, 0
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, alpha)
                rl = run_analytic_fcl(_cfg(s, args.tasks), cd, mode="local",
                                      lam=args.lam, label_space="shared")
                rf = run_analytic_fcl(_cfg(s, args.tasks), cd, mode="fed",
                                      lam=args.lam, label_space="shared")
                runs["local"].append(_slim(rl))
                runs["fed"].append(_slim(rf))
                if not args.no_ckks:
                    rc = run_analytic_fcl(_cfg(s, args.tasks, "ckks"), cd, mode="fed",
                                          lam=args.lam, label_space="shared")
                    runs["ckks"].append(_slim(rc))
                    w_diff = max(w_diff, _wdiff(rc, rf))
                    same += int(abs(rc["FAA"] - rf["FAA"]) < 1e-12 and
                                abs(rc["Forgetting"] - rf["Forgetting"]) < 1e-12)
            for m in ("local", "fed", "ckks"):
                if runs[m]:
                    row[f"{m}_FAA"], row[f"{m}_FAA_std"] = _ms(runs[m], "FAA")
                    row[f"{m}_Forgetting"], _ = _ms(runs[m], "Forgetting")
            row["gain_fed_minus_local"] = row["fed_FAA"] - row["local_FAA"]
            row["gain_per_seed"] = [f["FAA"] - l["FAA"] for f, l in zip(runs["fed"], runs["local"])]
            row["n_seeds"] = len(args.seeds)
            if runs["ckks"]:
                c0 = runs["ckks"][0]
                row.update({"ckks_same_as_plain_seeds": same,
                            "ckks_max_W_diff": w_diff, "backend": c0["backend"],
                            "ckks_max_dFAA": max(abs(c["FAA"] - f["FAA"]) for c, f in
                                                 zip(runs["ckks"], runs["fed"])),
                            "server_has_secret_key": c0["server_has_secret_key"],
                            "ckks_drift_abs_max": max(r["drift"]["drift_abs_max"] for r in runs["ckks"]),
                            "cond_max": max(r["cond_max"] for r in runs["ckks"])})
                out["D"].setdefault(name, {
                    "stat_floats": c0["stat_floats"],
                    "ciphertexts_per_clinic_per_task": c0["comm"]["ciphertexts_per_client_per_round"],
                    "mb_uploaded_per_clinic_per_task": c0["comm"]["bytes_per_round_uploaded"] / 3 / 1024 ** 2,
                    "encrypt_ms_all_clinics": c0["comm"]["encrypt_ms_per_round"],
                    "aggregate_ms": c0["comm"]["aggregate_ms_per_round"],
                    "decrypt_ms": c0["comm"]["decrypt_ms_per_round"],
                    "exchanges_per_task": 1})
            out["B"].append(row)
            ck = (f"  CKKS = plaintext in {same}/{len(args.seeds)}, max|dW| {w_diff:.1e}"
                  if runs["ckks"] else "")
            print(f"  {name:22s} n={n_per:<5d} alpha={str(alpha):5s} local {row['local_FAA']:.4f}"
                  f"  fed {row['fed_FAA']:.4f}  (+{row['gain_fed_minus_local']:.4f}){ck}")
    if out["D"]:
        print("\n=== D. Exchange cost (per clinic, one exchange per task) ===")
        for name, d in out["D"].items():
            print(f"  {name:22s} {d['stat_floats']} values, "
                  f"{d['ciphertexts_per_clinic_per_task']} ciphertexts, "
                  f"{d['mb_uploaded_per_clinic_per_task']:.2f} MB")


def part_C(args, paths, out):
    print("\n=== C. Cost of DP: noise on the statistics before encryption (3 clinics) ===")
    for name, tag in SINGLE[:2]:
        if tag not in paths:
            continue
        for n_per in (SIZES["big"], SIZES["small"]):
            loc = []
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, None)
                loc.append(run_analytic_fcl(_cfg(s, args.tasks), cd, mode="local",
                                            lam=args.lam, label_space="shared")["FAA"])
            out["C"].append({"dataset": name, "n_per_clinic": n_per, "eps": None,
                             "classifier": "ridge", "noise": "no exchange",
                             "FAA": float(np.mean(loc)), "FAA_std": float(np.std(loc)),
                             "n_seeds": len(loc)})
            print(f"  {name:22s} n={n_per:<5d} no exchange, no DP: FAA {np.mean(loc):.4f}")
            if args.dp_proj:
                # the strongest "working alone": lambda picked by the test accuracy (favours no exchange)
                best = None
                for lam_ in (0.1, 1.0):
                    v = [run_analytic_fcl(_cfg(s, args.tasks),
                                          build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, None),
                                          mode="local", lam=lam_, label_space="shared")["FAA"] for s in args.seeds]
                    if best is None or np.mean(v) > np.mean(best[1]):
                        best = (lam_, v)
                if np.mean(best[1]) > np.mean(loc):
                    out["C"].append({"dataset": name, "n_per_clinic": n_per, "eps": None, "classifier": "ridge",
                                     "noise": "no exchange, best lambda", "lam": best[0],
                                     "FAA": float(np.mean(best[1])), "FAA_std": float(np.std(best[1])),
                                     "n_seeds": len(best[1])})
                    print(f"  {name:22s} n={n_per:<5d} no exchange, lambda {best[0]:g} (best by test): "
                          f"FAA {np.mean(best[1]):.4f}")
                # the fair counterpart: lambda chosen on the clinic's own held-out images (LAM_GRID)
                v = [run_analytic_fcl(_cfg(s, args.tasks),
                                      build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, None),
                                      mode="local", lam=args.lam, label_space="shared",
                                      lam_grid=LAM_GRID)["FAA"] for s in args.seeds]
                out["C"].append({"dataset": name, "n_per_clinic": n_per, "eps": None, "classifier": "ridge",
                                 "noise": "no exchange, lambda by validation", "FAA": float(np.mean(v)),
                                 "FAA_std": float(np.std(v)), "n_seeds": len(v)})
                print(f"  {name:22s} n={n_per:<5d} no exchange, lambda by validation: FAA {np.mean(v):.4f}")
            variants = [(eps, clf, noise, {}) for eps in SIZES["eps"] for clf in ("ridge", "proto")
                        for noise in (("local", "distributed") if eps else ("local",))]
            if args.dp_proj:
                # centring on a noisy mean, then personal mixing of own and decrypted statistics
                variants += [(None, "ridge", "local", {"personal": True})]
                variants += [(eps, "ridge", "distributed", {"dp_center": True, "personal": True})
                             for eps in SIZES["eps"] if eps]
                # the same with lambda chosen on the clinic's own held-out images (as for working alone)
                variants += [(None, "ridge", "local", {"lam_grid": LAM_GRID}),
                             (None, "ridge", "local", {"personal": True, "lam_grid": LAM_GRID})]
                variants += [(eps, "ridge", "distributed", {"dp_center": True, "personal": True, "lam_grid": LAM_GRID})
                             for eps in SIZES["eps"] if eps]
            for eps, clf, noise, extra in variants:
                rs = []
                for s in args.seeds:
                    cd = build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, None)
                    rs.append(_slim(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", lam=args.lam,
                        label_space="shared", dp_eps=eps, dp_noise=noise, classifier=clf, **extra)))
                f, fs = _ms(rs, "FAA")
                out["C"].append({"dataset": name, "n_per_clinic": n_per, "eps": eps,
                                 "classifier": clf, "noise": noise if eps else None,
                                 "center": bool(extra.get("dp_center")),
                                 "personal": bool(extra.get("personal")),
                                 "lam_by_validation": bool(extra.get("lam_grid")),
                                 "FAA": f, "FAA_std": fs, "n_seeds": len(rs)})
                vt = ("+center" * bool(extra.get("dp_center")) + "+personal" * bool(extra.get("personal"))
                      + "+val-lambda" * bool(extra.get("lam_grid")))
                print(f"  {name:22s} n={n_per:<5d} eps={str(eps):5s} {clf:5s} "
                      f"noise={(noise if eps else '-') + vt:28s} FAA {f:.4f} ± {fs:.4f}")


def _attack_columns(rows, m0, m8):
    rows["mia"].append(m0["auc_loss"])
    rows["mia_dp8"].append(m8["auc_loss"])
    rows.setdefault("mia_best", []).append(m0["auc_best"])
    rows.setdefault("mia_tpr1", []).append(m0["tpr1_best"])
    rows.setdefault("mia_dp8_best", []).append(m8["auc_best"])
    rows.setdefault("mia_dp8_tpr1", []).append(m8["tpr1_best"])


def part_E(args, paths, out):
    ns = SIZES["small"]
    print(f"\n=== E. Number of clinics ({ns} images each, one specialty) ===")
    for name, tag in SINGLE[:2]:
        d = load_features(paths[tag])
        X, y = d[f"{name}_Xtr"], d[f"{name}_ytr"]
        for nc in SIZES["clinics"]:
            rows = {"local": [], "fed": [], "dp8_ridge": [], "dp8_proto": [],
                    "mia": [], "mia_dp8": []}
            if args.dp_proj:
                rows.update({"dp8_ridge_proj": [], "dp8_proto_proj": [], "dp8_ridge_center": [],
                             "dp8_proto_center_proj": [], "fed_personal": [], "dp8_ridge_center_personal": [],
                             "local_val": [], "fed_personal_val": [], "dp8_ridge_center_personal_val": []})
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, nc, ns, args.tasks, None)
                kw = dict(lam=args.lam, label_space="shared")
                rows["local"].append(run_analytic_fcl(_cfg(s, args.tasks), cd, mode="local", **kw)["FAA"])
                rows["fed"].append(run_analytic_fcl(_cfg(s, args.tasks), cd, mode="fed", **kw)["FAA"])
                rows["dp8_ridge"].append(run_analytic_fcl(
                    _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed", **kw)["FAA"])
                rows["dp8_proto"].append(run_analytic_fcl(
                    _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed",
                    classifier="proto", **kw)["FAA"])
                if args.dp_proj:            # the same DP after a fixed random projection (no privacy cost)
                    for clf in ("ridge", "proto"):
                        rows[f"dp8_{clf}_proj"].append(run_analytic_fcl(
                            _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed",
                            classifier=clf, dp_proj=args.dp_proj, **kw)["FAA"])
                    # centring on a noisy mean from the same budget (core.analytic, dp_center)
                    rows["dp8_ridge_center"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed",
                        dp_center=True, **kw)["FAA"])
                    rows["dp8_proto_center_proj"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed",
                        classifier="proto", dp_center=True, dp_proj=args.dp_proj, **kw)["FAA"])
                    # every clinic mixes its own exact statistics with the decrypted sum (core.analytic,
                    # personal): the weight of the others is chosen on its own held-out images
                    rows["fed_personal"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", personal=True, **kw)["FAA"])
                    rows["dp8_ridge_center_personal"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed",
                        dp_center=True, personal=True, **kw)["FAA"])
                    # lambda chosen on the clinic's own held-out images, alone and with exchange
                    rows["local_val"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="local", lam_grid=LAM_GRID, **kw)["FAA"])
                    rows["fed_personal_val"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", personal=True, lam_grid=LAM_GRID, **kw)["FAA"])
                    rows["dp8_ridge_center_personal_val"].append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", dp_eps=8.0, dp_noise="distributed",
                        dp_center=True, personal=True, lam_grid=LAM_GRID, **kw)["FAA"])
                _attack_columns(rows, membership_attack(X, y, s, ns, nc, lam=args.lam),
                                membership_attack(X, y, s, ns, nc, lam=args.lam, dp_eps=8.0,
                                                  dp_noise="distributed"))
            r = {"dataset": name, "n_clinics": nc, "n_per_clinic": ns, "n_seeds": len(args.seeds)}
            for k, v in rows.items():
                r[k], r[k + "_std"] = float(np.mean(v)), float(np.std(v))
            out["E"].append(r)
            print(f"  {name:22s} {nc:2d} clinics: local {r['local']:.4f}  fed {r['fed']:.4f}  "
                  f"fed+DP(eps<=8) ridge {r['dp8_ridge']:.4f} / proto {r['dp8_proto']:.4f}   "
                  f"attack AUC {r['mia_best']:.3f} (with DP {r['mia_dp8_best']:.3f})")


def part_F(args, paths, out):
    if args.no_ckks:
        return
    print("\n=== F. CKKS error amplified k times ===")
    for name, tag, n_per, alpha in (("almaty_pathmnist", "primary", SIZES["small"], 0.3),
                                    ("clinic_derma", "external", SIZES["small"], None)):
        if tag not in paths:
            continue
        for k in SIZES["ks"]:
            same, dfaa, wd = 0, [], 0.0
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, alpha)
                rp = run_analytic_fcl(_cfg(s, args.tasks), cd, mode="fed", lam=args.lam,
                                      label_space="shared")
                rc = run_analytic_fcl(_cfg(s, args.tasks, "ckks", k=k), cd, mode="fed",
                                      lam=args.lam, label_space="shared")
                same += int(abs(rc["FAA"] - rp["FAA"]) < 1e-12)
                dfaa.append(rc["FAA"] - rp["FAA"])
                wd = max(wd, _wdiff(rc, rp))
            out["F"].append({"dataset": name, "n_per_clinic": n_per, "alpha": alpha, "k": k,
                             "same_FAA_seeds": same, "n_seeds": len(args.seeds),
                             "dFAA_mean": float(np.mean(dfaa)),
                             "dFAA_absmax": float(np.max(np.abs(dfaa))), "max_W_diff": wd})
            print(f"  {name:22s} k={k:<8g} identical FAA in {same}/{len(args.seeds)}, "
                  f"max |dFAA| {np.max(np.abs(dfaa)):.4f}, max|dW| {wd:.1e}")


def part_G(args, paths, out):
    print("\n=== G. Membership inference by a participating clinic (decrypted sum) ===")
    for name, tag in SINGLE[:2]:
        d = load_features(paths[tag])
        X, y = d[f"{name}_Xtr"], d[f"{name}_ytr"]
        for n_per in SIZES["mia"]:
            for eps in (None, 8.0, 4.0, 1.0)[:len(SIZES["eps"])]:
                rs = [membership_attack(X, y, s, n_per, 3, lam=args.lam, dp_eps=eps)
                      for s in args.seeds]
                r = {"dataset": name, "n_per_clinic": n_per, "eps": eps, "n_seeds": len(rs)}
                for k in ("auc_loss", "auc_leverage", "auc_proto", "auc_calibrated", "auc_shadow",
                          "auc_best", "tpr1_loss", "tpr1_calibrated", "tpr1_shadow", "tpr1_best"):
                    r[k], r[k + "_std"] = _ms(rs, k)
                out["G"].append(r)
                print(f"  {name:22s} n={n_per:<4d} eps={str(eps):5s} AUC: loss "
                      f"{r['auc_loss']:.3f} ± {r['auc_loss_std']:.3f}, leverage {r['auc_leverage']:.3f}, "
                      f"proto {r['auc_proto']:.3f}, calibrated {r['auc_calibrated']:.3f}, shadow "
                      f"{r['auc_shadow']:.3f} | worst case AUC {r['auc_best']:.3f}, "
                      f"TPR@1%FPR {r['tpr1_best']:.3f}")


def part_H(args, paths, out):
    print("\n=== H. Five tasks and sensitivity to lambda (PathMNIST, 3 clinics x 150, non-IID) ===")
    name, tag = SINGLE[0]
    for tasks in (3, 5):
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            if tasks == 5 and lam != args.lam:
                continue
            fa = {"local": [], "fed": []}
            fg = []
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, 3, SIZES["small"], tasks, 0.3)
                for m in fa:
                    r = run_analytic_fcl(_cfg(s, tasks), cd, mode=m, lam=lam, label_space="shared")
                    fa[m].append(r["FAA"])
                    if m == "fed":
                        fg.append(r["Forgetting"])
            out["H"].append({"tasks": tasks, "lam": lam, "local": float(np.mean(fa["local"])),
                             "fed": float(np.mean(fa["fed"])), "fed_std": float(np.std(fa["fed"])),
                             "fed_forgetting": float(np.mean(fg)), "n_seeds": len(args.seeds)})
            print(f"  {tasks} tasks, lambda={lam:<7g} local {np.mean(fa['local']):.4f}  "
                  f"fed {np.mean(fa['fed']):.4f} ± {np.std(fa['fed']):.4f}")


def _head_cfg(seed, tasks, lr, crypto="plaintext"):
    cfg = _cfg(seed, tasks, crypto)
    cfg.train = TrainConfig(lr=lr, rounds_per_task=15, batches_per_round=10, batch_size=64)
    return cfg


def part_L(args, paths, out):
    print("\n=== L. Classifiers on the same splits: ridge / LDA (one exchange per task) "
          "and the gradient head (exchange every round) ===")
    variants = ["ridge_local", "ridge_fed", "lda_local", "lda_fed", "lda_ckks",
                "ridge_fed_dp8", "lda_fed_dp8", "proto_fed", "head_fed", "aligned_local", "aligned_fed"]
    for name, tag in SINGLE:
        if tag not in paths:
            continue
        n_have = len(load_features(paths[tag])[f"{name}_ytr"])
        for n_per, alpha in REGIMES:
            if 3 * n_per > n_have:
                n_per = (n_have // 3) // 50 * 50
            faa = {v: [] for v in variants}
            w_diff, rounds = 0.0, 0
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, alpha)

                def m2(mode, clf, crypto="plaintext", eps=None, cd=cd, s=s):
                    return run_analytic_fcl(_cfg(s, args.tasks, crypto), cd, mode=mode, lam=args.lam,
                                            label_space="shared", classifier=clf, dp_eps=eps)
                for clf in ("ridge", "lda"):
                    faa[f"{clf}_local"].append(m2("local", clf)["FAA"])
                    rf = m2("fed", clf)
                    faa[f"{clf}_fed"].append(rf["FAA"])
                    faa[f"{clf}_fed_dp8"].append(m2("fed", clf, eps=8.0)["FAA"])
                    if clf == "lda" and not args.no_ckks:
                        rc = m2("fed", clf, "ckks")
                        faa["lda_ckks"].append(rc["FAA"])
                        w_diff = max(w_diff, max(float(np.abs(x[:-1] - y[:-1]).max() / np.abs(y[:-1]).max())
                                                 for x, y in zip(rc["W_final"], rf["W_final"])))
                faa["proto_fed"].append(m2("fed", "proto")["FAA"])
                hc = _head_cfg(s, args.tasks, args.head_lr)
                faa["head_fed"].append(run_aligned_fcl(hc, cd, mode="fed", align=False)["FAA"])
                faa["aligned_local"].append(run_aligned_fcl(hc, cd, mode="local")["FAA"])
                ra = run_aligned_fcl(hc, cd, mode="fed")
                faa["aligned_fed"].append(ra["FAA"])
                rounds = ra["exchanges"] // args.tasks
            row = {"dataset": name, "n_per_clinic": n_per, "alpha": alpha, "n_seeds": len(args.seeds),
                   "head_lr": args.head_lr, "head_rounds_per_task": rounds, "head_floats": ra["head_floats"],
                   "lda_stat_floats": rc["stat_floats"] if faa["lda_ckks"] else None,
                   "lda_ckks_max_rel_W_diff": w_diff if faa["lda_ckks"] else None}
            for v in variants:
                if faa[v]:
                    row[v] = float(np.mean(faa[v]))
                    row[v + "_std"] = float(np.std(faa[v]))
            for a, b in (("lda_fed", "ridge_fed"), ("aligned_fed", "head_fed"),
                         ("aligned_fed", "ridge_fed"), ("lda_fed", "aligned_fed"),
                         ("lda_fed_dp8", "ridge_fed_dp8"), ("lda_fed", "lda_local"),
                         ("lda_fed", "proto_fed")):
                row[f"{a}_minus_{b}"] = [x - y for x, y in zip(faa[a], faa[b])]
            if faa["lda_ckks"]:
                row["lda_ckks_max_dFAA"] = max(abs(x - y) for x, y in zip(faa["lda_ckks"], faa["lda_fed"]))
            out["L"].append(row)
            print(f"  {name:22s} n={n_per:<5d} alpha={str(alpha):5s} ridge {row['ridge_fed']:.4f}  "
                  f"lda {row['lda_fed']:.4f}  head {row['head_fed']:.4f}  "
                  f"aligned head {row['aligned_fed']:.4f}", flush=True)

    out["L_sensitivity"] = []
    seeds = args.seeds[:3]
    for name, tag in SINGLE[:2]:
        if tag not in paths:
            continue
        for n_per, alpha in (REGIMES[0], REGIMES[-1]):
            for lr in (0.01, 0.03, 0.1):
                for ar in (5, 15, 40):
                    v = [run_aligned_fcl(_head_cfg(s, args.tasks, lr),
                                         build_single_specialty(paths[tag], name, s, 3, n_per,
                                                                args.tasks, alpha),
                                         mode="fed", align_rounds=ar)["FAA"] for s in seeds]
                    out["L_sensitivity"].append({"dataset": name, "n_per_clinic": n_per, "alpha": alpha,
                                                 "lr": lr, "align_rounds": ar, "n_seeds": len(seeds),
                                                 "FAA": float(np.mean(v)), "FAA_std": float(np.std(v))})
    # one encrypted run of the head exchange
    if not args.no_ckks:
        name, tag = SINGLE[0]
        n_per, alpha = REGIMES[-1]
        cd = build_single_specialty(paths[tag], name, args.seeds[0], 3, n_per, args.tasks, alpha)
        rp = run_aligned_fcl(_head_cfg(args.seeds[0], args.tasks, args.head_lr), cd, mode="fed")
        rc = run_aligned_fcl(_head_cfg(args.seeds[0], args.tasks, args.head_lr, "ckks"), cd, mode="fed")
        out["L_ckks"] = {"dataset": name, "n_per_clinic": n_per, "alpha": alpha, "seed": args.seeds[0],
                         "plain_FAA": rp["FAA"], "ckks_FAA": rc["FAA"], "exchanges": rc["exchanges"],
                         "ciphertexts_per_exchange": rc["comm"]["ciphertexts_per_client_per_round"],
                         "mb_uploaded_per_clinic_per_task":
                             rc["comm"]["bytes_per_round_uploaded"] / 3 / 1024 ** 2 * rc["exchanges"] / args.tasks,
                         "max_W_diff": _wdiff(rc, rp), "drift_abs_max": rc["drift"]["drift_abs_max"],
                         "server_has_secret_key": rc["server_has_secret_key"]}
        print(f"  head exchange under CKKS: FAA {rc['FAA']:.4f} (plaintext {rp['FAA']:.4f}), "
              f"{rc['exchanges']} exchanges")


R_LAM_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
R_HEAD = ((0.03, 15), (0.03, 40), (0.1, 15), (0.1, 40))      # (learning rate, alignment rounds)


def part_R(args, paths, out):
    """Robustness of the classifier comparison of part L (added after an independent review): the gradient
    head with SLCA alignment over a grid of learning rates and alignment rounds, reported with the setting
    that is best on the test images (a choice in hindsight that favours the head); ridge with lambda chosen
    on held-out images of every clinic (20 %, as in part C); LDA and prototypes with their preset settings."""
    print("\n=== R. Part L with tuned competitors of LDA ===")
    for name, tag in SINGLE:
        if tag not in paths:
            continue
        n_have = len(load_features(paths[tag])[f"{name}_ytr"])
        for n_per, alpha in REGIMES:
            if 3 * n_per > n_have:
                n_per = (n_have // 3) // 50 * 50
            res = {"lda_fed": [], "ridge_fed": [], "ridge_fed_val": [], "proto_fed": [], "lam_chosen": []}
            for lr, ar in R_HEAD:
                res[f"aligned_fed_lr{lr:g}_r{ar}"] = []
            for s in args.seeds:
                cd = build_single_specialty(paths[tag], name, s, 3, n_per, args.tasks, alpha)
                cfg = _cfg(s, args.tasks, "plaintext")
                for clf in ("lda", "ridge", "proto"):
                    res[f"{clf}_fed"].append(run_analytic_fcl(cfg, cd, mode="fed", lam=args.lam,
                                                              label_space="shared", classifier=clf)["FAA"])
                rv = run_analytic_fcl(cfg, cd, mode="fed", lam=args.lam, label_space="shared", lam_grid=R_LAM_GRID)
                res["ridge_fed_val"].append(rv["FAA"])
                res["lam_chosen"].append(rv.get("lam_chosen"))
                for lr, ar in R_HEAD:
                    res[f"aligned_fed_lr{lr:g}_r{ar}"].append(
                        run_aligned_fcl(_head_cfg(s, args.tasks, lr), cd, mode="fed", align_rounds=ar)["FAA"])
            heads = [f"aligned_fed_lr{lr:g}_r{ar}" for lr, ar in R_HEAD]
            best = max(heads, key=lambda k: np.mean(res[k]))
            row = {"dataset": name, "n_per_clinic": n_per, "alpha": alpha, "n_seeds": len(args.seeds),
                   "aligned_best_on_test": best, **res}
            for b in ("ridge_fed", "ridge_fed_val", "proto_fed", best):
                name_b = "aligned_best" if b == best else b
                row[f"lda_fed_minus_{name_b}"] = [x - y for x, y in zip(res["lda_fed"], res[b])]
            out["R"].append(row)
            print(f"  {name:22s} n={n_per:<5d} alpha={str(alpha):5s} lda {np.mean(res['lda_fed']):.4f}  "
                  f"ridge(val) {np.mean(res['ridge_fed_val']):.4f}  head best on test {np.mean(res[best]):.4f} "
                  f"({best})", flush=True)


def part_S(args, paths, out):
    if not os.path.exists(args.full):
        print(f"\n=== S. Large scale: {args.full} not found, skipped ===")
        print("    create it with: python scripts/prepare_features.py --federation primary --mode real "
              "--n_train 100000 --n_test 10000 --out " + features_file("primary_full"))
        return
    print("\n=== S. Large scale (full training set) ===")
    d = load_features(args.full)
    seeds = args.seeds[:5]
    for name, nc, n_per in SCALE:
        X, y = d[f"{name}_Xtr"], d[f"{name}_ytr"]
        if nc * n_per + 50 > len(y):
            continue
        rows = {"local": [], "fed": [], "mia": [], "mia_dp8": []}
        dp = {}
        for s in seeds:
            cd = build_single_specialty(args.full, name, s, nc, n_per, args.tasks, None,
                                        max_test=2000)
            kw = dict(lam=args.lam, label_space="shared")
            rows["local"].append(run_analytic_fcl(_cfg(s, args.tasks), cd, mode="local", **kw)["FAA"])
            rows["fed"].append(run_analytic_fcl(_cfg(s, args.tasks), cd, mode="fed", **kw)["FAA"])
            for eps in (8.0, 4.0, 1.0):
                for clf in ("ridge", "proto"):
                    dp.setdefault(f"dp{eps:g}_{clf}", []).append(run_analytic_fcl(
                        _cfg(s, args.tasks), cd, mode="fed", dp_eps=eps, dp_noise="distributed",
                        classifier=clf, **kw)["FAA"])
            _attack_columns(rows, membership_attack(X, y, s, n_per, nc, lam=args.lam),
                            membership_attack(X, y, s, n_per, nc, lam=args.lam, dp_eps=8.0,
                                              dp_noise="distributed"))
        rows.update(dp)
        r = {"dataset": name, "n_clinics": nc, "n_per_clinic": n_per, "n_seeds": len(seeds),
             "n_train_total": int(len(y))}
        for k, v in rows.items():
            r[k], r[k + "_std"] = float(np.mean(v)), float(np.std(v))
        out["S"].append(r)
        print(f"  {name:22s} {nc:2d} clinics x {n_per}: local {r['local']:.4f}  fed {r['fed']:.4f}  "
              f"DP eps<=8 {r['dp8_ridge']:.4f}/{r['dp8_proto']:.4f}  eps<=4 {r['dp4_ridge']:.4f}/{r['dp4_proto']:.4f}  "
              f"eps<=1 {r['dp1_ridge']:.4f}/{r['dp1_proto']:.4f} (ridge/proto)  "
              f"attack AUC {r['mia_best']:.3f} (with DP {r['mia_dp8_best']:.3f})", flush=True)


def part_T(args, paths, out):
    from core import mhe
    if not mhe.available():
        print("\n=== T. Threshold CKKS: mhe is not built (python scripts/build_mhe.py), skipped ===")
        return
    print("\n=== T. Threshold CKKS: nobody holds the full secret key ===")
    seeds = args.seeds[:5]
    # (dataset, file, images per clinic, alpha, clinics, decryption threshold, offline clinics)
    setups = [("almaty_pathmnist", "primary", SIZES["small"], 0.3, 3, None, ()),
              ("almaty_pathmnist", "primary", SIZES["big"], None, 3, None, ()),
              ("clinic_derma", "external", SIZES["small"], None, 3, None, ()),
              ("almaty_pathmnist", "primary", SIZES["small"], None, SIZES["clinics"][-1], None, ()),
              ("almaty_pathmnist", "primary", SIZES["small"], 0.3, 5, 3, (1, 4)),
              ("almaty_pathmnist", "primary", SIZES["small"], 0.3, 5, 3, ())]
    for name, tag, n_per, alpha, nc, thr_t, offline in setups:
        if tag not in paths:
            continue
        # (log scale, log smudging): 100/64 is the working setting; 52/30 and 52/40 show
        # that at a standard scale the smudging noise corrupts the linear solve
        variants = [(100, 64)] if (nc != 3 or alpha is None or args.quick) else [(52, 30), (52, 40), (100, 64)]
        for lsc, ls in variants:
            same, dfaa, wd, runs = 0, [], 0.0, []
            for s in seeds:
                cd = build_single_specialty(paths[tag], name, s, nc, n_per, args.tasks, alpha)
                rp = run_analytic_fcl(_cfg(s, args.tasks), cd, mode="fed", lam=args.lam,
                                      label_space="shared")
                cfg = _cfg(s, args.tasks, "threshold")
                cfg.log_smudge, cfg.log_scale = ls, lsc
                cfg.threshold_t, cfg.offline = thr_t, offline
                rt = run_analytic_fcl(cfg, cd, mode="fed", lam=args.lam, label_space="shared")
                same += int(abs(rt["FAA"] - rp["FAA"]) < 1e-12)
                dfaa.append(abs(rt["FAA"] - rp["FAA"]))
                wd = max(wd, _wdiff(rt, rp))
                runs.append(_slim(rt))
            r0 = runs[0]
            row = {"dataset": name, "n_per_clinic": n_per, "alpha": alpha, "n_clinics": nc,
                   "log_smudge": ls, "log_scale": lsc, "same_FAA_seeds": same,
                   "scheme": r0["threshold"]["scheme"], "offline": list(offline), "n_seeds": len(seeds),
                   "dFAA_absmax": float(max(dfaa)), "max_W_diff": wd,
                   "drift_abs_max": max(r["drift"]["drift_abs_max"] for r in runs),
                   "partial_corr_max": max(r["threshold"]["partial_corr"] for r in runs),
                   "partial_corr_bound": min(r["threshold"]["partial_corr_bound"] for r in runs),
                   "partial_rel_err_min": min(r["threshold"]["partial_rel_err"] for r in runs),
                   "backend": r0["backend"], "server_has_secret_key": r0["server_has_secret_key"],
                   "ciphertexts": r0["comm"]["ciphertexts_per_client_per_round"],
                   "mb_upload_per_clinic": r0["comm"]["bytes_per_round_uploaded"] / nc / 1024 ** 2,
                   "mb_dec_share": r0["threshold"]["share_bytes"] / 1024 ** 2,
                   "keygen_ms": float(np.mean([r["threshold"]["keygen_ms"] for r in runs])),
                   "encrypt_ms_all": float(np.mean([r["comm"]["encrypt_ms_per_round"] for r in runs])),
                   "aggregate_ms": float(np.mean([r["comm"]["aggregate_ms_per_round"] for r in runs])),
                   "decrypt_ms_all": float(np.mean([r["comm"]["decrypt_ms_per_round"] for r in runs]))}
            out["T"].append(row)
            print(f"  {name:20s} {r0['threshold']['scheme']:8s} offline {list(offline)!s:7s} "
                  f"{nc:2d} x {n_per:<5d} alpha={str(alpha):5s} scale 2^{lsc}, smudging 2^{ls}: "
                  f"identical FAA {same}/{len(seeds)}, max |dFAA| {max(dfaa):.4f}, max|dW| {wd:.1e}, "
                  f"sum error {row['drift_abs_max']:.1e}; one share short: |corr| "
                  f"{row['partial_corr_max']:.3f}", flush=True)


PARTS = {"A": part_A, "B": part_B, "C": part_C, "E": part_E, "F": part_F,
         "G": part_G, "H": part_H, "L": part_L, "R": part_R, "S": part_S, "T": part_T}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--head-lr", type=float, default=0.03, help="learning rate of the gradient head (part L)")
    ap.add_argument("--primary", default=features_file("primary"))
    ap.add_argument("--external", default=features_file("external"))
    ap.add_argument("--cohort", default=features_file("cohort"),
                    help="features of native-resolution images")
    ap.add_argument("--independent", default=features_file("independent"),
                    help="features of the independent datasets (scripts/prepare_independent.py)")
    ap.add_argument("--full", default=features_file("primary_full"),
                    help="features of the full training set (part S)")
    ap.add_argument("--out", default="results/analytic")
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=list(PARTS))
    ap.add_argument("--no-ckks", action="store_true")
    ap.add_argument("--dp-proj", type=int, default=None,
                    help="also run DP after a fixed random projection to this many dimensions (part E)")
    ap.add_argument("--quick", action="store_true", help="small sizes for code checks")
    args = ap.parse_args()
    if args.quick:
        args.parts = [k for k in args.parts if k != "S"]
        REGIMES[:] = [(200, None), (60, 0.3)]
        SINGLE[:] = SINGLE[:1] + SINGLE[3:4]
        args.cohort = args.independent = ""
        SIZES.update(big=200, small=60, clinics=(3, 5), mia=(30, 100), eps=(None, 8.0),
                     ks=(1.0, 1e4))
    paths = {k: p for k, p in (("primary", args.primary), ("external", args.external),
                               ("cohort", args.cohort), ("independent", args.independent))
             if p and os.path.exists(p)}
    if "primary" not in paths:
        sys.exit(f"feature file {args.primary} not found")

    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "analytic_results.json")
    out = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    out["args"] = vars(args)
    for k in args.parts:
        out[k] = []
        if k == "B":
            out["D"] = {}
        PARTS[k](args, paths, out)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  results saved: {p}")


if __name__ == "__main__":
    main()
