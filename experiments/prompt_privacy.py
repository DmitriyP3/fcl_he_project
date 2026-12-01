#!/usr/bin/env python3
"""Membership inference against method 1 with deep prompts, and the DP-SGD defence.

Scenario and training are those of deep_prompts.py (exchange every round). Three
observers are measured; in each case the question is whether an image was used
for training by another clinic.

  server, no encryption   sees the update of every clinic in every round. Score: the
                          cosine between the update and minus the gradient of the loss
                          on the candidate image, summed over the rounds of the last task.
  participating clinic    decrypts the average and subtracts its own update, i.e. sees
                          the sum of the updates of the other clinics. Same score.
  holder of the model     sees only the shared model: minus the loss on the candidate,
                          and the drop of the loss over the last task.
  server, ciphertexts     sees CKKS ciphertexts. Targeted test: the victim trains one
                          round with and without the target image; the observer gets the
                          update (plaintext) or the ciphertext (mean byte and length).

Members and non-members (--design holdout, the default): before training, the images
of the last task of every victim clinic are split at random in two halves within each
class; one half trains, the other half is never used and gives the non-members of the
same clinic. Members and non-members are then drawn from the same distribution (same
clinic, task and class mix), so an AUC above 0.5 can only come from membership. With
--design valpool (the earlier design) non-members are validation images matched to the
class mix of all victims together; under non-IID clinics the class mix of one clinic
then differs from that of the non-members, and an attack on one clinic partly detects
the class rather than the image. Reported: AUC and TPR at 1 % FPR.

With --eps the clinics train with DP-SGD (per-image clipping, Gaussian noise;
the privacy of an image is spent in the rounds of its own task) and the same
attacks are repeated. The clipping norm is a constant (--clip 1.0), well below the
per-image gradient norm at initialisation (about 9.4, --measure-clip), so every
gradient is clipped; the Adam step does not depend on the scale of the gradient.

    python experiments/prompt_privacy.py --pilot results/deep_prompts/pilot.json --seeds 1 2 3
    python experiments/prompt_privacy.py --pilot results/deep_prompts/pilot.json --eps 8 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from deep_prompts import (  # noqa: E402
    SETUPS,
    PromptClinic,
    _clinic,
    _task_data,
    cd_task,
    choose_config,
    load_split,
    run_prompt_stream,
    val_rows,
)
from l2p_real import DEV, Backbone, _index_clients  # noqa: E402

from core.attack import auc_score, cipher_features  # noqa: E402
from core.config import ExperimentConfig  # noqa: E402
from core.crypto import Aggregator  # noqa: E402
from core.dp_accountant import epsilon_composed, noise_for_epsilon, noise_for_epsilon_after  # noqa: E402


def tpr_at(scores, labels, fpr=0.01):
    neg = np.sort(scores[labels == 0])[::-1]
    thr = neg[min(len(neg) - 1, int(np.floor(fpr * len(neg))))]
    return float((scores[labels == 1] > thr).mean())


def report(scores, labels):
    return {"auc": float(auc_score(scores, labels)), "tpr1": tpr_at(scores, labels),
            "n_members": int(labels.sum()), "n_non_members": int((1 - labels).sum())}


def class_matched(y_members, y_pool, rng):
    """Rows of the pool with the class mix of the members (as many as the pool allows)."""
    out = []
    for c in np.unique(y_members):
        cand = np.nonzero(y_pool == c)[0]
        out.append(rng.choice(cand, min(len(cand), int((y_members == c).sum())), replace=False))
    return np.sort(np.concatenate(out))


@torch.no_grad()
def losses(bb, probe, img, y, batch=256):
    out = []
    for s in range(0, len(y), batch):
        with torch.autocast("cuda", enabled=(DEV == "cuda")):
            z, _ = probe.cls(bb, img[s:s + batch], None)
        lg = Fn.normalize(z.float(), dim=1) @ probe.W.T * probe.scale + probe.b
        out.append(Fn.cross_entropy(lg, y[s:s + batch], reduction="none"))
    return torch.cat(out).cpu().numpy()


def unit_grads(bb, probe, img, y, chunk=64):
    """Per-image loss gradients, normalised to unit length: [N, n_params]."""
    out = []
    for s in range(0, len(y), chunk):
        g = probe.sample_grads(bb, img[s:s + chunk], y[s:s + chunk])
        out.append(g / g.norm(dim=1, keepdim=True).clamp_min(1e-12))
    return torch.cat(out)


def holdout_split(clients, T, seed):
    """Random inclusion: in task T of every victim clinic (all but the last), each class is split
    at random in two halves; the first half stays for training, the second half is removed and
    returned as non-members (rows into the training images, global labels, owner clinic)."""
    rng = np.random.default_rng(40_000 + seed)
    out, rows, ys, owner = [], [], [], []
    for i, (cd, flag) in enumerate(clients):
        cd = copy.deepcopy(cd)
        if i < len(clients) - 1:
            tk = cd.tasks[T]
            keep = np.zeros(len(tk.y_train), dtype=bool)
            for c in np.unique(tk.y_train):
                idx = rng.permutation(np.nonzero(tk.y_train == c)[0])
                keep[idx[:(len(idx) + 1) // 2]] = True            # an odd image goes to training
            held = ~keep
            rows.append(np.asarray(tk.X_train)[held, 0].astype(np.int64))
            ys.append(np.asarray(tk.global_classes)[tk.y_train[held]])
            owner += [i] * int(held.sum())
            tk.X_train, tk.y_train = tk.X_train[keep], tk.y_train[keep]
        out.append((cd, flag))
    return out, (np.concatenate(rows), np.concatenate(ys).astype(np.int64), np.array(owner))


def passive(bb, clients, data, val, vrows, seed, lr, init, args, dp=None, held=None):
    """One training run with the attacks of the three observers on the last task.
    The attacker is the last clinic; the victims are the other clinics. held: non-members from
    holdout_split (default design); None: class-matched validation images (earlier design)."""
    flag = clients[0][1]
    cfg = ExperimentConfig(seed=seed, n_tasks=args.tasks, protocol="cil")
    probe = _clinic(bb, clients[0][0], flag, data, val, cfg.pool, "deep", lr, seed)
    T, n = args.tasks - 1, len(clients)
    rng = np.random.default_rng(20_000 + seed)
    Itr, Ival, yval = data[flag][0], val[flag][0], val[flag][1]
    mem_rows, mem_y, owner = [], [], []
    for i in range(n - 1):
        rows, y = cd_task(clients[i][0], T)
        mem_rows.append(rows)
        mem_y.append(y)
        owner += [i] * len(rows)
    mem_rows, mem_y, owner = torch.cat(mem_rows), torch.cat(mem_y), np.array(owner)
    if held is not None:          # non-members of the same clinics, task and class mix
        h_rows, h_y, h_owner = held
        img = torch.cat([Itr[mem_rows], Itr[torch.from_numpy(h_rows).to(DEV)]])
        y = torch.cat([mem_y, torch.from_numpy(h_y).to(DEV)])
        is_mem = np.r_[np.ones(len(mem_rows)), np.zeros(len(h_rows))].astype(int)
        first = np.r_[owner == 0, h_owner == 0]                      # clinic 0: its members and non-members
    else:
        non = class_matched(mem_y.cpu().numpy(), yval, rng)
        img = torch.cat([Itr[mem_rows], Ival[torch.from_numpy(non).to(DEV)]])
        y = torch.cat([mem_y, torch.from_numpy(yval[non]).to(DEV)])
        is_mem = np.r_[np.ones(len(mem_rows)), np.zeros(len(non))].astype(int)
        first = np.r_[owner == 0, np.ones(len(non), dtype=bool)]   # clinic 0 against non-members
    score = {"server_plaintext": np.zeros(len(y)), "participant": np.zeros(len(y))}
    start = {}

    def hook(t, r, cl, before, after):
        if t != T:
            return
        if r == 0:
            start["state"] = before[-1].copy()
        probe.load(before[-1])
        G = unit_grads(bb, probe, img, y)
        upd = [torch.from_numpy(a - b).float().to(DEV) for a, b in zip(after, before)]
        for name, d in (("server_plaintext", upd[0]), ("participant", sum(upd[:-1]))):
            score[name] += (-(G @ d) / d.norm().clamp_min(1e-12)).cpu().numpy()

    res = run_prompt_stream(bb, clients, data, val, vrows, seed, "fed", "deep", lr, args.tasks,
                            args.run_rounds, args.batches, args.batch, init=init, dp=dp, hook=hook,
                            keep_state=True)
    final = res.pop("_state")
    probe.load(start["state"])
    loss0 = losses(bb, probe, img, y)
    probe.load(final)
    loss1 = losses(bb, probe, img, y)
    out = {"FAA": res["FAA"], "val_acc": res["val_acc"], "lr": lr, "init": init or "zero",
           "rounds": args.run_rounds, "design": "holdout" if held is not None else "valpool",
           "attacks": {"server_plaintext": report(score["server_plaintext"][first], is_mem[first]),
                       "participant": report(score["participant"], is_mem),
                       "model_loss": report(-loss1, is_mem),
                       "model_loss_drop": report(loss0 - loss1, is_mem)}}
    out["worst_auc_participant"] = max(out["attacks"][k]["auc"] for k in
                                       ("participant", "model_loss", "model_loss_drop"))
    out["worst_tpr1_participant"] = max(out["attacks"][k]["tpr1"] for k in
                                        ("participant", "model_loss", "model_loss_drop"))
    if not dp:
        out["_start"] = start["state"]
    return out


def targeted(bb, clients, data, val, seed, lr, state, args, n_targets=100):
    """In/out test of one round: plaintext update against CKKS ciphertexts."""
    flag = clients[0][1]
    cfg = ExperimentConfig(seed=seed, n_tasks=args.tasks, protocol="cil")
    agg = Aggregator(cfg, mode="ckks")
    rng = np.random.default_rng(30_000 + seed)
    Itr, Ival, yval = data[flag][0], val[flag][0], val[flag][1]
    base = _clinic(bb, clients[0][0], flag, data, val, cfg.pool, "deep", lr, seed)
    rows, y = _task_data(base, args.tasks - 1)
    targets = rng.choice(len(yval), n_targets, replace=False)
    sc = {"plaintext": [], "ciphertext_byte": [], "ciphertext_len": []}
    labels = []
    for j in targets:
        xj, yj = Ival[int(j):int(j) + 1], torch.tensor([int(yval[j])], device=DEV)
        base.load(state)
        g = unit_grads(bb, base, xj, yj)[0]
        for world in (1, 0):
            img = torch.cat([Itr[rows], xj]) if world else Itr[rows]
            yy = torch.cat([y, yj]) if world else y
            c = PromptClinic(base.cd, {"train": img}, {"train": None}, cfg.pool, "deep", lr, seed)
            c.load(state)
            r_ = np.random.default_rng(seed)                     # the same batches in both worlds
            for _ in range(args.batches):
                pick = torch.from_numpy(r_.choice(len(yy), min(args.batch, len(yy)), replace=False)).to(DEV)
                with torch.autocast("cuda", enabled=(DEV == "cuda")):
                    z = bb.forward_deep(img[pick], c.prompts)
                loss = Fn.cross_entropy(Fn.normalize(z.float(), dim=1) @ c.W.T * c.scale + c.b, yy[pick])
                c.opt.zero_grad(set_to_none=True)
                loss.backward()
                c.opt.step()
            upd = c.state() - state
            d = torch.from_numpy(upd).float().to(DEV)
            sc["plaintext"].append(float(-(g @ d) / d.norm().clamp_min(1e-12)))
            length, byte = cipher_features(agg, upd)
            sc["ciphertext_byte"].append(byte)
            sc["ciphertext_len"].append(length)
            labels.append(world)
    labels = np.array(labels)
    return {k: {"auc": float(auc_score(np.array(v), labels)), "n": int(len(labels))} for k, v in sc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--setups", nargs="+", default=["blood_n1000", "path_n1000", "blood_n150_noniid"],
                    choices=list(SETUPS))
    ap.add_argument("--pilot", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eps", type=float, nargs="*", default=[], help="DP-SGD budgets to run")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--targets", type=int, default=100)
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=None, help="default: 15 with --lr, chosen from the pilot")
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--design", choices=["holdout", "valpool"], default="holdout",
                    help="non-members: held-out half of the victims' last task (default) or validation images")
    ap.add_argument("--no-targeted", action="store_true", help="skip the in/out test against ciphertexts")
    ap.add_argument("--test-set", choices=["dev", "confirm"], default="dev",
                    help="test images for FAA (see deep_prompts.TEST_SET); the attacks use training images")
    ap.add_argument("--nondeterministic", action="store_true",
                    help="allow non-deterministic GPU kernels (faster, runs may differ when repeated)")
    ap.add_argument("--measure-clip", action="store_true",
                    help="print the per-image gradient norms at initialisation and exit")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "deep_prompts", "privacy.json"))
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dp-mode", choices=["local", "dist"], default="local",
                    help="local: every clinic adds the full noise to its own steps; dist: distributed DP, "
                         "noise sigma/sqrt(n-1) per clinic on gradient sums added under encryption")
    ap.add_argument("--dp-rounds", type=int, nargs="+", default=None, help="rounds per task of the DP runs")
    ap.add_argument("--dp-batches", type=int, nargs="+", default=None, help="steps per round of the DP runs")
    ap.add_argument("--dp-lrs", type=float, nargs="+", default=None, help="learning rates of the DP runs")
    ap.add_argument("--dp-config", default=None,
                    help="JSON {regime: {mode, rounds, batches, lr}} chosen by a DP pilot on validation")
    ap.add_argument("--no-plain", action="store_true", help="skip the runs without DP")
    ap.add_argument("--dp-init", choices=["none", "proto"], nargs="+", default=["none"],
                    help="proto: the head starts from centred prototypes of method 2 released under DP with "
                         "half of the budget (zCDP split 1:8 between their mean and class sums); DP-SGD gets "
                         "the rest (RDP composition, core.dp_accountant.noise_for_epsilon_after)")
    args = ap.parse_args()
    import deep_prompts
    deep_prompts.TEST_SET = args.test_set
    if not args.nondeterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if (args.lr is None) == (args.pilot is None):
        raise SystemExit("give either --lr or --pilot FILE")
    if args.fresh and os.path.exists(args.out):
        os.remove(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    pilot = json.load(open(args.pilot, encoding="utf-8")) if args.pilot else None

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1, ensure_ascii=False)

    bb = Backbone()
    data, val = {}, {}
    for f in sorted({SETUPS[s]["flag"] for s in args.setups}):
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(f)
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        data[f] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        val[f] = (Iv_g, yv, bb.cls_features(Iv_g))
    for s in args.setups:
        flag = SETUPS[s]["flag"]
        if pilot is None:
            lr, init, rounds = args.lr, None, args.rounds or 15
        else:
            lr, init, rounds = choose_config(pilot, s, "deep", "fed", args.rounds)[:3]
        args.run_rounds = rounds
        for seed in args.seeds:
            clients = _index_clients(SETUPS[s], seed, args.tasks, data, incremental="data")
            held = None
            if args.design == "holdout" and not args.measure_clip:
                clients, held = holdout_split(clients, args.tasks - 1, seed)
            vrows = val_rows(clients, val[flag][1], seed)
            sfx = ("" if args.design == "valpool" else "|holdout") + (
                "" if args.test_set == "dev" else f"|test={args.test_set}")
            if args.measure_clip:
                cfg = ExperimentConfig(seed=seed, n_tasks=args.tasks, protocol="cil")
                c = _clinic(bb, clients[0][0], flag, data, val, cfg.pool, "deep", lr, seed)
                rows, y = _task_data(c, 0)
                g = torch.cat([c.sample_grads(bb, c.img["train"][rows[i:i + 64]], y[i:i + 64])
                               for i in range(0, len(rows), 64)]).norm(dim=1).cpu().numpy()
                print(f"{s} seed {seed}: per-image gradient norm at initialisation: median "
                      f"{np.median(g):.3f}, 10 % {np.quantile(g, 0.1):.3f}, 90 % {np.quantile(g, 0.9):.3f}")
                continue
            key = f"{s}|privacy|eps=none|seed={seed}{sfx}"
            if key not in done and not args.no_plain:
                r = passive(bb, clients, data, val, vrows, seed, lr, init, args, held=held)
                start = r.pop("_start")
                if not args.no_targeted:
                    r["targeted"] = targeted(bb, clients, data, val, seed, lr, start, args, args.targets)
                done[key] = r
                save()
                print(f"[privacy] {key}: FAA {r['FAA']:.4f}  " + "  ".join(
                    f"{k} AUC {v['auc']:.3f} TPR@1% {v['tpr1']:.3f}" for k, v in r["attacks"].items())
                    + "  targeted: " + "  ".join(f"{k} {v['auc']:.3f}" for k, v in r.get("targeted", {}).items()),
                    flush=True)
            if args.dp_config:
                cfgs = json.load(open(args.dp_config, encoding="utf-8"))
                c_ = cfgs.get(s.split("_", 1)[1]) or cfgs["n1000"]
                variants = [(c_["mode"], c_["rounds"], c_["batches"], c_["lr"], c_.get("init", "none"))]
            else:
                variants = [(args.dp_mode, R, B, L, I) for R in (args.dp_rounds or [rounds])
                            for B in (args.dp_batches or [args.batches]) for L in (args.dp_lrs or [lr])
                            for I in args.dp_init]
            for eps, (mode_, R, B, L, I) in [(e, v) for e in args.eps for v in variants]:
                dsfx = ("" if (mode_, R, B, L, I) == ("local", rounds, args.batches, lr, "none")
                        else f"|dp={mode_},r{R},b{B},lr{L:g}" + ("" if I == "none" else f",init={I}"))
                key = f"{s}|privacy|eps={eps:g}|seed={seed}{sfx}{dsfx}"
                if key in done:
                    continue
                n_task = min(len(t.y_train) for cd, _ in clients for t in cd.tasks)
                q = min(1.0, args.batch / n_task)
                steps = R * B
                if I == "proto":
                    zi = noise_for_epsilon(1.0, 1, args.delta, eps / 2)
                    zinit = {"z_center": 3.0 * zi, "z_proto": zi / np.sqrt(1.0 - 1.0 / 9.0)}
                    sigma = noise_for_epsilon_after([(1.0, zinit["z_center"], 1), (1.0, zinit["z_proto"], 1)],
                                                    q, steps, args.delta, eps)
                    dp_t = (args.clip, sigma, mode_, zinit)
                else:
                    sigma = noise_for_epsilon(q, steps, args.delta, eps)
                    dp_t = (args.clip, sigma, mode_)
                saved = (args.run_rounds, args.batches)
                args.run_rounds, args.batches = R, B
                r = passive(bb, clients, data, val, vrows, seed, L, "dpproto" if I == "proto" else init, args,
                            dp=dp_t, held=held)
                args.run_rounds, args.batches = saved
                prior = ([(1.0, zinit["z_center"], 1), (1.0, zinit["z_proto"], 1)] if I == "proto" else [])
                r.update({"eps_target": eps, "eps": epsilon_composed(prior + [(q, sigma, steps)], args.delta)[0],
                          "dp_init": I,
                          "delta": args.delta, "noise_multiplier": sigma, "clip": args.clip,
                          "sampling_rate": q, "steps": steps, "dp_mode": mode_, "dp_rounds": R,
                          "dp_batches": B, "dp_lr": L})
                done[key] = r
                save()
                print(f"[privacy] {key}: sigma {sigma:.2f}  FAA {r['FAA']:.4f}  " + "  ".join(
                    f"{k} AUC {v['auc']:.3f} TPR@1% {v['tpr1']:.3f}" for k, v in r["attacks"].items()),
                    flush=True)
    save()


if __name__ == "__main__":
    main()
