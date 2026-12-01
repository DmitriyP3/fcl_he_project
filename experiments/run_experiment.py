#!/usr/bin/env python3
"""Method 1 (prompt-pool exchange): all experiment scenarios.

    single       one run (debugging)
    crypto       plaintext vs CKKS aggregation: accuracy and forgetting
    sensitivity  the measured CKKS error amplified k times
    attack       PromptMIA-style membership inference at several observation levels
    defense      effect of update normalisation on accuracy and forgetting
    external     the crypto comparison repeated on an independent federation
    temporal     leakage of the task schedule from the sequence of updates
    aggregation  plain averaging vs per-slot usage weighting
    dpsgd        DP-SGD with a per-patient (eps, delta) guarantee

    python experiments/run_experiment.py --scenario crypto --protocol cil --seeds 1 2 3
    python experiments/run_experiment.py --scenario attack --seeds 1 2 3 --targets 400
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.attack import DEFENSES, OBSERVATIONS, run_attack  # noqa: E402
from core.config import DefenseConfig, DPSGDConfig, ExperimentConfig, TrainConfig  # noqa: E402
from core.data import build_federation  # noqa: E402
from core.federation import run_federated_continual  # noqa: E402
from core.profile import features_file  # noqa: E402


def make_cfg(args, seed: int, crypto: str, defense_mode: str) -> ExperimentConfig:
    cfg = ExperimentConfig(
        seed=seed,
        n_clients=args.clients,
        n_tasks=args.tasks,
        crypto_mode=crypto,
        protocol=args.protocol,
        max_train_per_client=args.max_train,
        max_test_per_client=args.max_test,
        features_path=args.features,
        out_dir=args.out,
    )
    cfg.train = TrainConfig(
        lr=args.lr,
        rounds_per_task=args.rounds,
        batches_per_round=args.batches,
        batch_size=args.batch,
    )
    cfg.defense = DefenseConfig(mode=defense_mode, C=args.C, C_K=args.C, C_P=args.C,
                                sigma=getattr(args, "sigma", 0.0))
    cfg.aggregation = getattr(args, "agg", "uniform")
    cfg.dpsgd = DPSGDConfig(z=getattr(args, "dpsgd_z", 0.0),
                            clip=getattr(args, "dpsgd_clip", 1.0),
                            delta=getattr(args, "dpsgd_delta", 1e-5),
                            clip_mode=getattr(args, "dpsgd_clip_mode", "global"),
                            clip_head=getattr(args, "dpsgd_clip_head", 1.0),
                            clip_prompt=getattr(args, "dpsgd_clip_prompt", 0.03),
                            clip_key=getattr(args, "dpsgd_clip_key", 1.0))
    return cfg


def one_run(cfg, verbose=True) -> dict:
    clients_data = build_federation(cfg, verbose=verbose)
    return run_federated_continual(cfg, clients_data, verbose=verbose)


def print_R(R):
    R = np.array(R)
    T = R.shape[0]
    print("\n    accuracy matrix R (row: after task i, column: task j)")
    print("         " + "".join(f"   task{j}" for j in range(T)))
    for i in range(T):
        print(f"    after{i} " + "".join(f"   {R[i, j]:.3f}" for j in range(T)))


def summarize_runs(rs):
    faa = np.array([r["FAA"] for r in rs])
    fg = np.array([r["Forgetting"] for r in rs])
    bwt = np.array([r["BWT"] for r in rs])
    kb = float(np.mean([r["comm"]["kb_per_round_total"] for r in rs]))
    return {
        "FAA_mean": float(faa.mean()), "FAA_std": float(faa.std()),
        "Forgetting_mean": float(fg.mean()), "Forgetting_std": float(fg.std()),
        "BWT_mean": float(bwt.mean()), "BWT_std": float(bwt.std()),
        "kb_per_round": kb, "n_seeds": len(rs),
    }


def save(args, tag, results, summary=None):
    os.makedirs(args.out, exist_ok=True)
    slim = [{k: v for k, v in r.items() if k not in ("norm_log", "observations")}
            for r in results]
    path = os.path.join(args.out, f"{tag}_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"results": slim, "summary": summary,
                   "args": vars(args)}, f, indent=2, ensure_ascii=False)
    print(f"\n  results saved: {path}")


def banner(title):
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def scenario_single(args):
    cfg = make_cfg(args, args.seeds[0], args.crypto, args.defense)
    res = one_run(cfg)
    print_R(res["R"])
    print(f"\n  FAA         = {res['FAA']:.4f}")
    print(f"  Forgetting  = {res['Forgetting']:.4f}")
    print(f"  BWT         = {res['BWT']:.4f}")
    print(f"  protocol    = {cfg.protocol}")
    print(f"  backend     = {res['backend']}")
    if res.get("server_has_secret_key") is not None:
        print(f"  server holds secret key: {res['server_has_secret_key']}")
    c = res["comm"]
    print(f"  traffic     = {c['kb_per_round_total']:.1f} KB/round, total {c['mb_total']:.2f} MB")
    save(args, "single", [res])


def scenario_crypto(args):
    banner(f"CKKS vs plaintext aggregation: accuracy and forgetting "
           f"(protocol {args.protocol}, {args.tasks} tasks)")
    all_res = []
    for mode in ["plaintext", "ckks"]:
        for seed in args.seeds:
            cfg = make_cfg(args, seed, mode, args.defense)
            print(f"\n--- {mode}, seed={seed} ---")
            res = one_run(cfg, verbose=args.verbose)
            res["mode"], res["seed"] = mode, seed
            all_res.append(res)
            extra = ""
            if "drift" in res:
                extra = f"  aggregate error <= {res['drift']['drift_abs_max']:.1e}"
            print(f"    FAA={res['FAA']:.4f}  Forgetting={res['Forgetting']:.4f}  "
                  f"BWT={res['BWT']:.4f}  ({res['backend']}){extra}")

    print("\n" + "=" * 78 + "\n SUMMARY\n" + "=" * 78)
    print(f"{'mode':<12} {'FAA':>16} {'Forgetting':>16} {'BWT':>16} {'KB/round':>12}")
    summary = {}
    for mode in ["plaintext", "ckks"]:
        s = summarize_runs([r for r in all_res if r["mode"] == mode])
        summary[mode] = s
        print(f"{mode:<12} {s['FAA_mean']:>8.4f}±{s['FAA_std']:.4f} "
              f"{s['Forgetting_mean']:>8.4f}±{s['Forgetting_std']:.4f} "
              f"{s['BWT_mean']:>8.4f}±{s['BWT_std']:.4f} {s['kb_per_round']:>12.1f}")

    same = 0
    for seed in args.seeds:
        p = next(r for r in all_res if r["mode"] == "plaintext" and r["seed"] == seed)
        c = next(r for r in all_res if r["mode"] == "ckks" and r["seed"] == seed)
        same += int(abs(p["FAA"] - c["FAA"]) < 1e-9 and
                    abs(p["Forgetting"] - c["Forgetting"]) < 1e-9)
    d_faa = summary["ckks"]["FAA_mean"] - summary["plaintext"]["FAA_mean"]
    d_fg = summary["ckks"]["Forgetting_mean"] - summary["plaintext"]["Forgetting_mean"]
    print(f"\n  CKKS - plaintext:  dFAA = {d_faa:+.4f},  dForgetting = {d_fg:+.4f}")
    print(f"  identical seeds: {same} of {len(args.seeds)}")
    summary["paired_identical"] = same
    save(args, "crypto", all_res, summary)


def scenario_sensitivity(args):
    banner("Sensitivity: CKKS error amplified k times")
    base = []
    for seed in args.seeds:
        r = one_run(make_cfg(args, seed, "plaintext", args.defense), verbose=args.verbose)
        base.append(r)
    b = summarize_runs(base)
    print(f"\n  plaintext reference: FAA={b['FAA_mean']:.4f}  Forgetting={b['Forgetting_mean']:.4f}")

    rows = []
    for k in args.amplify:
        rs = []
        for seed in args.seeds:
            cfg = make_cfg(args, seed, "ckks", args.defense)
            cfg.ckks.error_amplify = float(k)
            rs.append(one_run(cfg, verbose=args.verbose))
        s = summarize_runs(rs)
        drift = float(np.mean([r["drift"]["drift_l2_per_round"] for r in rs if "drift" in r]))
        row = {"amplify": float(k), **s,
               "dFAA": s["FAA_mean"] - b["FAA_mean"],
               "dForgetting": s["Forgetting_mean"] - b["Forgetting_mean"],
               "raw_ckks_error_l2_per_round": drift}
        rows.append(row)
        print(f"  k={k:<10.0f} FAA={s['FAA_mean']:.4f}  Forgetting={s['Forgetting_mean']:.4f}  "
              f"dFAA={row['dFAA']:+.4f}  dForgetting={row['dForgetting']:+.4f}")

    detect = next((r["amplify"] for r in rows if r["amplify"] > 1 and
                   (abs(r["dFAA"]) > 1e-4 or abs(r["dForgetting"]) > 1e-4)), None)
    degrade = next((r["amplify"] for r in rows if abs(r["dFAA"]) > 0.01), None)
    print("\n" + "-" * 78)
    print(f"  measured CKKS error (L2 per round): {rows[0]['raw_ckks_error_l2_per_round']:.2e}")
    print(f"  first detectable effect at k = {detect}" if detect
          else "  no effect detected over the whole range")
    print(f"  accuracy drop > 0.01 at k = {degrade}" if degrade
          else f"  no accuracy drop > 0.01 up to k = {args.amplify[-1]:.0f}")
    save(args, "sensitivity", rows, {"baseline": b, "detect_at": detect,
                                      "degrade_at": degrade})


OBS_LABELS = {
    "slot_plain": "per-slot update (FL without encryption)",
    "slot_keys_only": "keys only (prompts encrypted)",
    "aggregate_slot": "sum of updates (secure aggregation)",
    "total_norm": "update norm only",
    "ciphertext": "CKKS ciphertexts only (mean byte)",
    "ciphertext_len": "CKKS ciphertext length only",
}


def scenario_attack(args):
    banner("PromptMIA-style membership inference: what actually protects")
    per_seed = []
    for seed in args.seeds:
        cfg = make_cfg(args, seed, "plaintext", "none")
        cd = build_federation(cfg, verbose=False)
        print(f"\n--- seed={seed}: {args.targets} targets, batch {args.attack_batch}, "
              f"{args.warmup} warm-up rounds ---")
        r = run_attack(cfg, cd, n_targets=args.targets, attack_batch=args.attack_batch,
                       warmup_rounds=args.warmup, verbose=args.verbose)
        print(f"    trap slots {r['trap_slots']}; target selects all traps: "
              f"{r['target_selects_traps']:.2f}; other images hit a trap: "
              f"{r['false_trap_rate']:.2f}")
        per_seed.append(r)

    print("\n" + "=" * 78)
    print(" SUMMARY: AUC (mean over seeds); 0.5 = random guessing")
    print("=" * 78)
    print(f"{'observation':<46}" + "".join(f"{d:>14}" for d in DEFENSES))
    summary = {}
    for o in OBSERVATIONS:
        cells = []
        for d in DEFENSES:
            key = f"{o}|{d}"
            vals = [r["table"][key] for r in per_seed if key in r["table"]]
            if not vals:
                cells.append("-")
                continue
            auc = np.array([v["AUC"] for v in vals])
            adv = np.array([v["Adv"] for v in vals])
            summary[key] = {"AUC_mean": float(auc.mean()), "AUC_std": float(auc.std()),
                            "Adv_mean": float(adv.mean()), "Adv_std": float(adv.std()),
                            "n_seeds": len(vals)}
            cells.append(f"{auc.mean():.3f}±{auc.std():.3f}")
        print(f"{OBS_LABELS[o]:<46}" + "".join(f"{c:>14}" for c in cells))
    save(args, "attack", per_seed, summary)


def scenario_defense(args):
    banner("Update normalisation: effect on accuracy and forgetting")
    all_res = []
    for mode in DEFENSES:
        for seed in args.seeds:
            cfg = make_cfg(args, seed, args.crypto, mode)
            print(f"\n--- defense={mode}, seed={seed} ---")
            res = one_run(cfg, verbose=args.verbose)
            res["defense"], res["seed"] = mode, seed
            sums = np.array([n["sum_norm"] for n in res["norm_log"]])
            res["sum_norm_mean"], res["sum_norm_std"] = float(sums.mean()), float(sums.std())
            all_res.append(res)
            print(f"    FAA={res['FAA']:.4f}  Forgetting={res['Forgetting']:.4f}  "
                  f"norm: {sums.mean():.4f}±{sums.std():.4f}  "
                  f"[{res['backend']}, {res['comm']['kb_per_round_total']:.0f} KB/round]")

    print("\n" + "=" * 78 + "\n SUMMARY\n" + "=" * 78)
    print(f"{'defense':<16} {'FAA':>16} {'Forgetting':>16} {'norm std':>14}")
    summary = {}
    for mode in DEFENSES:
        rs = [r for r in all_res if r["defense"] == mode]
        s = summarize_runs(rs)
        s["sum_norm_std"] = float(np.mean([r["sum_norm_std"] for r in rs]))
        summary[mode] = s
        print(f"{mode:<16} {s['FAA_mean']:>8.4f}±{s['FAA_std']:.4f} "
              f"{s['Forgetting_mean']:>8.4f}±{s['Forgetting_std']:.4f} "
              f"{s['sum_norm_std']:>14.6f}")
    save(args, "defense", all_res, summary)


def scenario_external(args):
    banner("Reproduction on an independent federation (models trained from scratch)")
    feds = {"primary": args.features, "external": args.features_external}
    for tag, path in feds.items():
        if not os.path.exists(path):
            raise SystemExit(
                f"\nFeature file for federation '{tag}' not found: {path}\n"
                f"Run: python scripts/prepare_features.py --federation {tag} --mode real")
    all_res = []
    for fed_tag, path in feds.items():
        print(f"\n{'#' * 78}\n# FEDERATION: {fed_tag}\n{'#' * 78}")
        for crypto in ["plaintext", "ckks"]:
            for seed in args.seeds:
                cfg = make_cfg(args, seed, crypto, "none")
                cfg.features_path = path
                print(f"\n--- {fed_tag} | {crypto} | seed={seed} ---")
                res = one_run(cfg, verbose=args.verbose)
                res.update(federation=fed_tag, mode=crypto, seed=seed)
                all_res.append(res)
                print(f"    FAA={res['FAA']:.4f}  Forgetting={res['Forgetting']:.4f}  "
                      f"clients={res['config']['n_clients']}")

    print("\n" + "=" * 78 + "\n SUMMARY\n" + "=" * 78)
    summary = {}
    for fed_tag in feds:
        for crypto in ["plaintext", "ckks"]:
            rs = [r for r in all_res if r["federation"] == fed_tag and r["mode"] == crypto]
            summary[f"{fed_tag}|{crypto}"] = summarize_runs(rs)
            s = summary[f"{fed_tag}|{crypto}"]
            print(f"{fed_tag:<12} {crypto:<11} FAA={s['FAA_mean']:.4f}±{s['FAA_std']:.4f}  "
                  f"Forgetting={s['Forgetting_mean']:.4f}")
        d = (summary[f"{fed_tag}|ckks"]["Forgetting_mean"] -
             summary[f"{fed_tag}|plaintext"]["Forgetting_mean"])
        print(f"  {fed_tag}: CKKS - plaintext forgetting = {d:+.5f}")
    save(args, "external", all_res, summary)


def scenario_temporal(args):
    """Leakage of the task schedule.

    Observers: the server (plaintext updates, their sum under secure aggregation,
    or only ciphertexts under CKKS) and a participating clinic, which after
    decryption knows the sum of the other clinics' updates.
    Attackers: weak (per-slot profile, 10 values) and strong (whole update via a
    256-d random projection; raw ciphertext bytes for CKKS).
    """
    banner("Temporal leakage: what the sequence of updates reveals")
    if getattr(args, "control", False):
        print(" CONTROL RUN: every phase trains on the same task, so there is no task to leak.")
        print(" Compare with the main run using experiments/compare_temporal.py.")

    rows = {}

    def add(name, weak, strong, tasks, run):
        r = rows.setdefault(name, {"weak": [], "strong": [], "tasks": [], "runs": []})
        r["weak"].extend(weak)
        r["strong"].extend(strong)
        r["tasks"].extend(tasks)
        r["runs"].append(run)

    def per_client(a):
        return [a[:, c, :] for c in range(a.shape[1])]

    def run(seed, crypto, dmode, sigma):
        args.sigma = sigma
        cfg = make_cfg(args, seed, crypto, dmode)
        cfg.record_observations = True
        cfg.control_same_task = bool(getattr(args, "control", False))
        r = one_run(cfg, verbose=args.verbose)
        args.sigma = 0.0
        return r, r.pop("observations")

    for seed in args.seeds:
        r, o = run(seed, "plaintext", "none", 0.0)
        n = o["slot"].shape[1]
        add("plain FL - server (client updates)",
            per_client(o["slot"]), per_client(o["p_slot"]), [o["task"]] * n, r)
        add("secure aggregation - server (sum visible)",
            [o["agg_slot"]], [o["p_agg"]], [o["task"]], r)
        add("plain FL - participating clinic",
            per_client(o["insider"]), per_client(o["p_insider"]), [o["task"]] * n, r)
        print(f"  seed={seed}  {'plaintext':<28} FAA={r['FAA']:.4f}  Forgetting={r['Forgetting']:.4f}")
        variants = [("CKKS", "none", 0.0, True),
                    ("CKKS + clipping", "dp", 0.0, False)]
        variants += [(f"CKKS + noise sigma={sg:g} (hybrid)", "dp", sg,
                      sg == args.insider_sigmas[-1]) for sg in args.insider_sigmas]
        for label, dmode, sg, server_row in variants:
            r, o = run(seed, "ckks", dmode, sg)
            if server_row and o["cipher_hist"] is not None:
                k = o["cipher_hist"].shape[1]
                add(f"{label} - server (ciphertexts only)",
                    per_client(o["cipher_hist"]), per_client(o["p_cipher"]),
                    [o["task"]] * k, r)
            add(f"{label} - participating clinic",
                per_client(o["insider"]), per_client(o["p_insider"]),
                [o["task"]] * o["insider"].shape[1], r)
            print(f"  seed={seed}  {label:<28} FAA={r['FAA']:.4f}  "
                  f"Forgetting={r['Forgetting']:.4f}  [{r['backend']}]")

        for sg in args.sigmas:
            r, o = run(seed, "plaintext", "dp", sg)
            add(f"DP noise sigma={sg:g}, no encryption - server",
                per_client(o["slot"]), per_client(o["p_slot"]),
                [o["task"]] * o["slot"].shape[1], r)
            print(f"  seed={seed}  {'DP sigma=' + format(sg, 'g'):<28} FAA={r['FAA']:.4f}  "
                  f"Forgetting={r['Forgetting']:.4f}")

    os.makedirs(args.out, exist_ok=True)
    obs_path = os.path.join(args.out, "temporal_observations.npz")
    np.savez_compressed(obs_path, data=np.array(
        {k: {"weak": v["weak"], "strong": v["strong"], "tasks": v["tasks"],
             "FAA": [x["FAA"] for x in v["runs"]],
             "Forgetting": [x["Forgetting"] for x in v["runs"]]}
         for k, v in rows.items()}, dtype=object))

    summary = summarize_temporal(rows, args.n_perm, getattr(args, "smooth", 0))
    save(args, "temporal", [x for d in rows.values() for x in d["runs"]], summary)
    print(f"  observations saved: {obs_path}")


def summarize_temporal(rows, n_perm, smooth=0):
    from core.leakage import evaluate_sequences
    print("\n" + "=" * 78)
    print(" SUMMARY: leakage (excess over chance, 95% CI, p) and accuracy")
    if smooth and smooth > 1:
        print(f" The attackers average observations over {smooth} neighbouring rounds")
    print("=" * 78)
    print(f"{'observer':<58}  {'weak attacker':<30}{'strong attacker':<30}{'FAA':>7}{'Forg.':>8}")
    summary = {}

    def fmt(m):
        star = "*" if m["p_value"] < 0.05 else " "
        return (f"{m['excess']:+.3f} [{m['excess_ci_lo']:+.2f};{m['excess_ci_hi']:+.2f}]"
                f" p={m['p_value']:.3f}{star}")

    for name, d in rows.items():
        mw = evaluate_sequences(d["weak"], d["tasks"], seed=0, n_perm=n_perm, smooth=smooth)
        ms = evaluate_sequences(d["strong"], d["tasks"], seed=1, n_perm=n_perm, smooth=smooth)
        faa = d["FAA"] if "FAA" in d else [x["FAA"] for x in d["runs"]]
        fg = d["Forgetting"] if "Forgetting" in d else [x["Forgetting"] for x in d["runs"]]
        summary[name] = {"weak": mw, "strong": ms,
                         "FAA": float(np.mean(faa)), "Forgetting": float(np.mean(fg))}
        print(f"{name:<58}  {fmt(mw):<30}{fmt(ms):<30}"
              f"{np.mean(faa):>7.4f}{np.mean(fg):>8.4f}")
    print("\n  excess: how much better than chance the observer recovers the current task;")
    print("  * marks p < 0.05 (permutation test).")
    return summary


def scenario_aggregation(args):
    """Plain averaging vs usage weighting (a clinic's contribution to a slot is
    weighted by how many of its images selected that slot), with and without
    clipping; usage weighting is also run under CKKS."""
    banner("Pool aggregation: plain averaging vs usage weighting")
    saved_agg, saved_sigma = args.agg, getattr(args, "sigma", 0.0)
    args.sigma = 0.0
    groups = {}
    for agg in ["uniform", "usage"]:
        args.agg = agg
        for dmode, dname in [("none", "no clipping"), ("dp", "with clipping")]:
            name = f"{agg:<8} {dname}"
            for seed in args.seeds:
                cfg = make_cfg(args, seed, "plaintext", dmode)
                r = one_run(cfg, verbose=args.verbose)
                groups.setdefault(name, []).append(r)
                print(f"  {name:<24} seed={seed}  FAA={r['FAA']:.4f}  "
                      f"Forgetting={r['Forgetting']:.4f}")
    args.agg = "usage"
    for seed in args.seeds:
        cfg = make_cfg(args, seed, "ckks", "none")
        r = one_run(cfg, verbose=args.verbose)
        groups.setdefault("usage    no clipping, CKKS", []).append(r)
        print(f"  {'usage CKKS':<24} seed={seed}  FAA={r['FAA']:.4f}  "
              f"Forgetting={r['Forgetting']:.4f}  [{r['backend']}]")
    args.agg, args.sigma = saved_agg, saved_sigma

    print("\n" + "=" * 78 + "\n SUMMARY\n" + "=" * 78)
    print(f"{'rule':<32}{'FAA':>18}{'Forgetting':>18}{'KB/round':>11}")
    summary = {}
    for name, rs in groups.items():
        sm = summarize_runs(rs)
        summary[name] = sm
        print(f"{name:<32}{sm['FAA_mean']:>10.4f}±{sm['FAA_std']:.4f}"
              f"{sm['Forgetting_mean']:>10.4f}±{sm['Forgetting_std']:.4f}"
              f"{sm['kb_per_round']:>11.1f}")
    for dname in ["no clipping", "with clipping"]:
        a = groups[f"uniform  {dname}"]
        b = groups[f"usage    {dname}"]
        dF = [y["FAA"] - x["FAA"] for x, y in zip(a, b)]
        dG = [y["Forgetting"] - x["Forgetting"] for x, y in zip(a, b)]
        wins = sum(1 for d in dG if d < 0)
        print(f"\n  {dname}: usage - uniform  dFAA={np.mean(dF):+.4f}  "
              f"dForgetting={np.mean(dG):+.4f}  (lower forgetting in {wins} of {len(dG)} seeds)")
    same = all(abs(x["FAA"] - y["FAA"]) < 1e-9 and abs(x["Forgetting"] - y["Forgetting"]) < 1e-9
               for x, y in zip(groups["usage    no clipping"], groups["usage    no clipping, CKKS"]))
    print(f"  usage: CKKS identical to plaintext in every seed: {'yes' if same else 'no'}")
    save(args, "aggregation", [r for rs in groups.values() for r in rs], summary)


def scenario_dpsgd(args):
    """DP-SGD over the pool and the head with a per-patient guarantee.

    An image is used only in the steps of its own task, so the per-patient eps
    is that of one task (parallel composition).
    """
    from core.dp_accountant import noise_for_epsilon
    banner("Per-patient guarantee: DP-SGD (+ CKKS)")

    cfg0 = make_cfg(args, args.seeds[0], "plaintext", "none")
    cd0 = build_federation(cfg0, verbose=False)
    n_min = min(len(t.X_train) for cd in cd0 for t in cd.tasks if len(t.X_train) > 0)
    q = min(1.0, args.batch / n_min)
    steps = args.rounds * args.batches
    print(f"  smallest task: {n_min} images, q = {q:.4f}, steps per task = {steps},"
          f" delta = {args.dpsgd_delta:g}")
    # noise calibrated on the smallest task (worst case); the eps of every task
    # is then computed exactly from the steps actually taken
    targets = list(args.dpsgd_eps)
    zs = [noise_for_epsilon(q, steps, args.dpsgd_delta, e) for e in targets]
    for e, z in zip(targets, zs):
        print(f"    target eps <= {e:<4g} -> noise multiplier z = {z:.2f}")
    print(f"  learning rate: {args.lr:g}")

    groups = {}

    def run(label, crypto, z):
        args.dpsgd_z = z
        for seed in args.seeds:
            cfg = make_cfg(args, seed, crypto, "none")
            r = one_run(cfg, verbose=args.verbose)
            groups.setdefault(label, []).append(r)
            eps = r.get("privacy", {}).get("eps_per_patient", float("inf"))
            eps_s = "      -" if eps > 1e6 else f"{eps:>7.2f}"
            print(f"  {label:<26} seed={seed}  eps={eps_s}  FAA={r['FAA']:.4f}  "
                  f"Forgetting={r['Forgetting']:.4f}  [{r['backend']}]")
        args.dpsgd_z = 0.0

    run("no DP", "plaintext", 0.0)
    # Same DP-SGD pipeline (Poisson sampling, per-example clipping) with
    # negligible noise: separates the cost of clipping from the cost of noise.
    run("clipping, no noise", "plaintext", 1e-12)
    for e, z in zip(targets, zs):
        run(f"DP-SGD eps<={e:g}", "plaintext", z)
    ec, zc = targets[-1], zs[-1]
    run(f"DP-SGD eps<={ec:g} + CKKS", "ckks", zc)

    print("\n" + "=" * 78 + "\n SUMMARY\n" + "=" * 78)
    print(f"{'variant':<28}{'eps/patient':>14}{'eps sequential':>16}{'FAA':>18}{'Forgetting':>18}")
    summary = {}
    for name, rs in groups.items():
        sm = summarize_runs(rs)
        pr = [r.get("privacy", {}) for r in rs]
        e1 = max((p.get("eps_per_patient", float("inf")) for p in pr), default=float("inf"))
        e2 = max((p.get("eps_if_sequential_all_tasks", float("inf")) for p in pr),
                 default=float("inf"))
        sm.update(eps_per_patient=e1, eps_if_sequential=e2)
        summary[name] = sm
        es1 = "-" if e1 > 1e6 else f"{e1:.2f}"
        es2 = "-" if e2 > 1e6 else f"{e2:.2f}"
        print(f"{name:<28}{es1:>14}{es2:>16}"
              f"{sm['FAA_mean']:>10.4f}±{sm['FAA_std']:.4f}"
              f"{sm['Forgetting_mean']:>10.4f}±{sm['Forgetting_std']:.4f}")
    ref = summary["clipping, no noise"]
    base = summary["no DP"]
    print("\n  clipping alone (no noise vs no DP):"
          f"  dFAA = {ref['FAA_mean'] - base['FAA_mean']:+.4f},"
          f"  dForgetting = {ref['Forgetting_mean'] - base['Forgetting_mean']:+.4f}")
    print("  cost of the noise (DP-SGD vs clipping without noise):")
    for e in targets:
        sm = summary[f"DP-SGD eps<={e:g}"]
        print(f"    eps <= {e:<4g}  dFAA = {sm['FAA_mean'] - ref['FAA_mean']:+.4f}  "
              f"dForgetting = {sm['Forgetting_mean'] - ref['Forgetting_mean']:+.4f}")
    a, b = groups[f"DP-SGD eps<={ec:g}"], groups[f"DP-SGD eps<={ec:g} + CKKS"]
    same = all(abs(x["FAA"] - y["FAA"]) < 1e-9 for x, y in zip(a, b))
    print(f"\n  DP-SGD under CKKS identical to plaintext in every seed: {'yes' if same else 'no'}")
    save(args, "dpsgd", [r for rs in groups.values() for r in rs], summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="crypto",
                    choices=["single", "crypto", "sensitivity", "attack",
                             "defense", "external", "temporal", "aggregation", "dpsgd"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--protocol", choices=["til", "cil"], default="til",
                    help="til: task id known at test time; cil: task id unknown")
    ap.add_argument("--rounds", type=int, default=15, help="federated rounds per task")
    ap.add_argument("--batches", type=int, default=10, help="local steps per round")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crypto", choices=["plaintext", "ckks"], default="plaintext")
    ap.add_argument("--defense", choices=list(DEFENSES) + ["dp"], default="none")
    ap.add_argument("--dpsgd_z", type=float, default=0.0, help="DP-SGD noise multiplier (0 = off)")
    ap.add_argument("--dpsgd_clip", type=float, default=1.0, help="DP-SGD per-example clipping bound")
    ap.add_argument("--dpsgd_delta", type=float, default=1e-5)
    ap.add_argument("--dpsgd_clip_mode", choices=["global", "group"], default="global")
    ap.add_argument("--dpsgd_clip_head", type=float, default=1.0)
    ap.add_argument("--dpsgd_clip_prompt", type=float, default=0.03)
    ap.add_argument("--dpsgd_clip_key", type=float, default=1.0)
    ap.add_argument("--dpsgd_eps", type=float, nargs="+", default=[8.0, 4.0, 2.0, 1.0],
                    help="dpsgd scenario: target eps values")
    ap.add_argument("--control", action="store_true",
                    help="temporal: control run, every phase on the same task (cil only)")
    ap.add_argument("--smooth", type=int, default=0,
                    help="temporal: attackers average over N neighbouring rounds")
    ap.add_argument("--n_perm", type=int, default=30, help="temporal: permutations per sequence")
    ap.add_argument("--insider_sigmas", type=float, nargs="+", default=[0.03, 0.1],
                    help="temporal: noise levels of the CKKS + noise hybrid")
    ap.add_argument("--agg", choices=["uniform", "usage"], default="uniform")
    ap.add_argument("--sigma", type=float, default=0.0, help="noise multiplier for --defense dp")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0, 5.0],
                    help="temporal: DP noise levels without encryption (0 = clipping only)")
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--max_train", type=int, default=2000, help="per task")
    ap.add_argument("--max_test", type=int, default=500, help="per task")
    ap.add_argument("--features", default=features_file("primary"))
    ap.add_argument("--features_external", default=features_file("external"))
    ap.add_argument("--amplify", type=float, nargs="+",
                    default=[1, 10, 100, 1000, 10000, 100000, 1000000])
    ap.add_argument("--targets", type=int, default=400, help="attack targets")
    ap.add_argument("--attack_batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=10, help="warm-up rounds before the attack")
    ap.add_argument("--out", default="results")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    {"single": scenario_single, "crypto": scenario_crypto,
     "sensitivity": scenario_sensitivity, "attack": scenario_attack,
     "defense": scenario_defense, "external": scenario_external,
     "temporal": scenario_temporal, "aggregation": scenario_aggregation,
     "dpsgd": scenario_dpsgd}[args.scenario](args)


if __name__ == "__main__":
    main()
