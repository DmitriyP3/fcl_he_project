#!/usr/bin/env python3
"""Leakage of the hybrid as a whole to a participating clinic, and the hybrid under differential privacy.

The hybrid exchanges, per task, the prompt updates of every round and two one-shot sums: of the frozen features
(method 2) and of the prompted features. A participating clinic (the attacker, the last clinic) decrypts the
aggregates and removes its own part, so it holds, for the last task:
  * the sum of the other clinics' prompt updates in every round (as in experiments/prompt_privacy.py);
  * the others' sums G, C of the frozen and of the prompted features of that task (exactly: the cumulative sums
    of this and of the previous task differ by the sums of this task);
  * the shared model (head and prompts).
Members are the images of the last task of the victim clinics; non-members are the other half of the same
clinics' task images, split at random within every class before training (random inclusion, the design of
prompt_privacy.py --design holdout). Scores of the attacker:
  updates      cosine between the others' update and minus the gradient on the candidate (prompt_privacy.py)
  frozen_lev   -f^T (G + lam I)^-1 f on the frozen sums;   frozen_loss: error of the ridge model from them
  prompt_lev   the same on the prompted sums;             prompt_loss
  model_loss   minus the loss of the final shared model
  combined     the mean of the standardised updates, frozen_lev and prompt_lev scores (no labels needed)
Reported: AUC and TPR at 1 % FPR of every score and the worst of them.

Under DP (--eps): DP-SGD on the prompts with distributed noise (results/deep_prompts/dp_config.json) and Gaussian
noise on both sums (deep_prompts.run_prompt_stream dp_sums, distributed); half of the budget goes to the two sums,
the rest to the DP-SGD steps (RDP composition, core.dp_accountant). The classifier is the validation-free mixture
of the paper (argmax of log_softmax(LDA from the frozen sums) + 0.5 (log_softmax(head) + log_softmax(LDA from
the prompted sums))), so no validation statistics have to be released. Without DP the same pipeline runs with
zero noise (the reference). FAA of the head alone (method 1), of LDA from the frozen sums (method 2) and of the
mixture are reported for both.

    python experiments/hybrid_privacy.py --pilot results/deep_prompts/pilot.json --setups blood_n1000 \\
        --seeds 81 82 83 --eps 8 --out results/deep_prompts/hybrid_privacy.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from deep_prompts import (  # noqa: E402
    SETUPS,
    _clinic,
    cd_task,
    choose_config,
    load_split,
    run_prompt_stream,
    val_rows,
)
from l2p_real import DEV, Backbone, _index_clients  # noqa: E402
from prompt_privacy import holdout_split, losses, report, unit_grads  # noqa: E402

from core.analytic import SENSITIVITY_LDA, feature_map  # noqa: E402
from core.config import ExperimentConfig  # noqa: E402
from core.dp_accountant import epsilon_composed, noise_for_epsilon, noise_for_epsilon_after  # noqa: E402


def log_softmax(S):
    S = S - S.max(1, keepdims=True)
    return S - np.log(np.exp(S).sum(1, keepdims=True))


def faa(d, pred):
    """FAA from per-image predictions: accuracy per (clinic, task) segment, averaged."""
    ok = pred == d["test_y"]
    seg = d["test_clinic"].astype(int) * 100 + d["test_task"].astype(int)
    return float(np.mean([ok[seg == s].mean() for s in np.unique(seg)]))


def sums_scores(F, members_F, y_members, K, lam, noise_sd, rng, y_cand):
    """Leverage and ridge-loss scores of candidates F against the sums of the members (plus Gaussian noise of
    the given standard deviation on every packed entry, as the participant sees them under DP)."""
    d = F.shape[1]
    Y = np.eye(K)[y_members]
    G, C = members_F.T @ members_F, members_F.T @ Y
    if noise_sd > 0:
        E = rng.normal(0.0, noise_sd, (d, d))
        G = G + (np.triu(E) + np.triu(E, 1).T)           # symmetric noise, as unpacked from the packed vector
        C = C + rng.normal(0.0, noise_sd, C.shape)
    A_inv = np.linalg.inv(G + lam * np.eye(d))
    # f^T (G + lam I)^-1 f is LOWER for a member: by Sherman-Morrison it is h / (1 + h) of the value h the
    # same image would have if it were left out of G, so the membership score is its negative
    lev = np.einsum("ij,jk,ik->i", F, A_inv, F)
    loss = ((F @ (A_inv @ C) - np.eye(K)[y_cand]) ** 2).sum(1)
    return -lev, -loss


def std(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def one_run(bb, s, seed, data, val, pilot, args, eps, dump_dir):
    flag = SETUPS[s]["flag"]
    lr, init, rounds = choose_config(pilot, s, "deep", "fed")[:3]
    clients = _index_clients(SETUPS[s], seed, args.tasks, data, incremental="data")
    T = args.tasks - 1
    clients, held = holdout_split(clients, T, seed)
    vrows = val_rows(clients, val[flag][1], seed)
    n = len(clients)
    K = clients[0][0].n_classes_all
    dp, z_sums, acct = None, 0.0, {}
    batches = args.batches
    if eps is not None:
        cfgs = json.load(open(args.dp_config, encoding="utf-8"))
        c_ = cfgs.get(s.split("_", 1)[1]) or cfgs["n1000"]
        rounds, batches, lr = c_["rounds"], c_["batches"], c_["lr"]
        n_task = min(len(t.y_train) for cd, _ in clients for t in cd.tasks)
        q = min(1.0, args.batch / n_task)
        steps = rounds * batches
        # half of the budget to the two sums (each image enters each sum once): two Gaussian releases with
        # multiplier z cost as one with z / sqrt 2
        z_sums = np.sqrt(2.0) * noise_for_epsilon(1.0, 1, args.delta, eps / 2)
        prior = [(1.0, z_sums, 1), (1.0, z_sums, 1)]
        sigma = noise_for_epsilon_after(prior, q, steps, args.delta, eps)
        dp = (args.clip, sigma, c_["mode"])
        acct = {"eps_target": eps, "eps": epsilon_composed(prior + [(q, sigma, steps)], args.delta)[0],
                "delta": args.delta, "noise_multiplier_sgd": sigma, "noise_multiplier_sums": z_sums,
                "sampling_rate": q, "steps": steps, "dp_mode": c_["mode"], "rounds": rounds, "lr": lr}
    # candidates: members (last task of the victims) and the held-out halves of the same clinics
    mem_rows, mem_y = [], []
    for i in range(n - 1):
        r_, y_ = cd_task(clients[i][0], T)
        mem_rows.append(r_)
        mem_y.append(y_)
    mem_rows, mem_y = torch.cat(mem_rows), torch.cat(mem_y)
    h_rows, h_y, _ = held
    rows = torch.cat([mem_rows, torch.from_numpy(h_rows).to(DEV)])
    y = torch.cat([mem_y, torch.from_numpy(h_y).to(DEV)])
    is_mem = np.r_[np.ones(len(mem_rows)), np.zeros(len(h_rows))].astype(int)
    Itr = data[flag][0]
    img = Itr[rows]
    cfg = ExperimentConfig(seed=seed, n_tasks=args.tasks, protocol="cil")
    probe = _clinic(bb, clients[0][0], flag, data, val, cfg.pool, "deep", lr, seed)
    score = np.zeros(len(y))
    start = {}

    def hook(t, r, cl, before, after):
        if t != T:
            return
        if r == 0:
            start["state"] = before[-1].copy()
        probe.load(before[-1])
        G = unit_grads(bb, probe, img, y)
        upd = [torch.from_numpy(a - b).float().to(DEV) for a, b in zip(after, before)]
        d_ = sum(upd[:-1])                                    # the others' update, as the participant sees it
        score[:] += (-(G @ d_) / d_.norm().clamp_min(1e-12)).cpu().numpy()

    dump = {}
    res = run_prompt_stream(bb, clients, data, val, vrows, seed, "fed", "deep", lr, args.tasks, rounds, batches,
                            args.batch, init=init, dp=dp, hook=hook, keep_state=True, dump=dump,
                            dp_sums=z_sums)
    final = res.pop("_state")
    probe.load(start["state"])
    loss0 = losses(bb, probe, img, y)
    probe.load(final)
    loss1 = losses(bb, probe, img, y)
    # features of the candidates: frozen and with the final prompts (those of the last task)
    Qf = feature_map(data[flag][4][rows].double().cpu().numpy())
    Pf = feature_map(probe.features(bb, rows).double().cpu().numpy())
    ycand = y.cpu().numpy()
    m = is_mem == 1
    rng = np.random.default_rng(50_000 + seed)
    sd = z_sums * SENSITIVITY_LDA                       # noise of the others' sum
    lam = 1e-2 + 2.0 * sd * np.sqrt(Qf.shape[1])
    f_lev, f_loss = sums_scores(Qf, Qf[m], ycand[m], K, lam, sd, rng, ycand)
    p_lev, p_loss = sums_scores(Pf, Pf[m], ycand[m], K, lam, sd, rng, ycand)
    attacks = {"updates": report(score, is_mem), "frozen_lev": report(f_lev, is_mem),
               "frozen_loss": report(f_loss, is_mem), "prompt_lev": report(p_lev, is_mem),
               "prompt_loss": report(p_loss, is_mem), "model_loss": report(-loss1, is_mem),
               "model_loss_drop": report(loss0 - loss1, is_mem),
               "combined": report(std(score) + std(f_lev) + std(p_lev), is_mem)}
    out = {"FAA_head": res["FAA"], "lr": lr, "rounds": rounds, "members": int(m.sum()),
           "non_members": int((~m).sum()), "attacks": attacks,
           "worst_auc": max(v["auc"] for v in attacks.values()),
           "worst_tpr1": max(v["tpr1"] for v in attacks.values()), **acct}
    lt = {k: log_softmax(dump[f"test_{k}"].astype(np.float64)) for k in ("ldaf", "head", "ldap")}
    out["FAA_lda_frozen"] = faa(dump, lt["ldaf"].argmax(1))
    out["FAA_lda_prompt"] = faa(dump, lt["ldap"].argmax(1))
    out["FAA_mixture"] = faa(dump, (lt["ldaf"] + 0.5 * (lt["head"] + lt["ldap"])).argmax(1))
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        tag = "none" if eps is None else f"{eps:g}"
        np.savez_compressed(os.path.join(dump_dir, f"{s}_eps_{tag}_seed_{seed}.npz"), **dump)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setups", nargs="+", default=["blood_n1000", "blood_n150_noniid", "path_n150_noniid"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[81, 82, 83])
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--dp-config", default=os.path.join(ROOT, "results", "deep_prompts", "dp_config.json"))
    ap.add_argument("--eps", type=float, nargs="*", default=[8.0])
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--test-set", choices=["dev", "confirm"], default="confirm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None, help="directory for the per-image scores")
    args = ap.parse_args()
    import deep_prompts
    deep_prompts.TEST_SET = args.test_set
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    pilot = json.load(open(args.pilot, encoding="utf-8"))
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bb = Backbone()
    data, val = {}, {}
    for f in sorted({SETUPS[s]["flag"] for s in args.setups}):
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(f)
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        data[f] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        val[f] = (Iv_g, yv, bb.cls_features(Iv_g))
    for s in args.setups:
        for seed in args.seeds:
            for eps in [None] + list(args.eps):
                key = f"{s}|hybrid_privacy|eps={'none' if eps is None else f'{eps:g}'}|seed={seed}|test={args.test_set}"
                if key in done:
                    continue
                r = one_run(bb, s, seed, data, val, pilot, args, eps, args.dump)
                done[key] = r
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(done, fh, indent=1, ensure_ascii=False)
                print(f"[hybrid privacy] {key}: FAA head {r['FAA_head']:.4f} LDA frozen {r['FAA_lda_frozen']:.4f} "
                      f"mixture {r['FAA_mixture']:.4f}; worst AUC {r['worst_auc']:.3f} TPR@1% {r['worst_tpr1']:.3f}; "
                      + "  ".join(f"{k} {v['auc']:.3f}" for k, v in r["attacks"].items()), flush=True)


if __name__ == "__main__":
    main()
