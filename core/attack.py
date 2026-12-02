"""Membership inference against the prompt pool (PromptMIA-style, method 1).

Game:
  1. The federation trains for a few warm-up rounds.
  2. A malicious server replaces N pool slots with trap keys aimed at a target
     image q*, so that q* selects all of them.
  3. The victim clinic takes one training step on a batch that contains q*
     (member) or not (non-member; q* drawn from the test split).
  4. The attacker guesses membership from what it actually observes.

Observation levels:
  slot_plain      per-slot plaintext update of the victim (FL without encryption)
  slot_keys_only  prompts encrypted, keys in the clear
  aggregate_slot  plaintext sum of all updates (secure aggregation without HE)
  total_norm      only the victim's update norm ||dK|| + ||dP||
  ciphertext      only the victim's CKKS ciphertexts (mean byte value)
  ciphertext_len  serialized ciphertext length

For every level and every update transform the AUC and the advantage
max |TPR - FPR| are reported; AUC 0.5 means guessing.
"""
from __future__ import annotations

import copy

import numpy as np

from .crypto import HAS_TENSEAL, Aggregator
from .federation import _global_labels, _mask, build_clients, local_training
from .metrics import apply_defense

OBSERVATIONS = ["slot_plain", "slot_keys_only", "aggregate_slot",
                "total_norm", "ciphertext", "ciphertext_len"]
DEFENSES = ["none", "global", "percomponent"]


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.round(scores.astype(np.float64), 10)
    r = _rankdata(s)
    pos = labels == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def advantage(scores: np.ndarray, labels: np.ndarray) -> float:
    """max over thresholds of |TPR - FPR|."""
    s = np.round(scores.astype(np.float64), 10)
    thr = np.unique(s)
    pos = labels == 1
    best = 0.0
    for t in thr:
        tpr = float((s[pos] >= t).mean())
        fpr = float((s[~pos] >= t).mean())
        best = max(best, abs(tpr - fpr))
    return best


def craft_pool(keys, prompts, q, n_adv, rng, delta_min=0.02, delta=0.05,
               slots=None):
    """Trap keys following Algorithm 2 of PromptMIA.

    The cosine similarity of a trap to the target is drawn just above the
    target's best similarity to the benign keys; the rest of the direction is
    random and orthogonal to the target. The target selects all traps, other
    images hit some of them but rarely all. `slots` are the slots to replace
    (the least used ones, so that benign keys keep serving normal images).
    """
    K = keys.copy()
    M = K.shape[0]
    if slots is None:
        slots = list(range(M - n_adv, M))
    slots = list(slots)
    benign = [m for m in range(M) if m not in slots]
    scale = float(np.linalg.norm(K[benign], axis=1).mean())
    qn = q / (np.linalg.norm(q) + 1e-12)
    Kb = K[benign] / (np.linalg.norm(K[benign], axis=1, keepdims=True) + 1e-12)
    s_max = float((Kb @ qn).max())
    lo = min(max(s_max + delta_min, 0.05), 0.998)
    hi = min(max(s_max + delta_min + delta, lo + 0.001), 0.999)
    for m in slots:
        s = float(rng.uniform(lo, hi))
        r = rng.standard_normal(qn.shape)
        o = r - (r @ qn) * qn
        o /= (np.linalg.norm(o) + 1e-12)
        K[m] = (s * qn + np.sqrt(max(1.0 - s * s, 0.0)) * o) * scale
    return K, prompts.copy(), slots


def slot_ratio(dK, dP, slots, use_prompts=True):
    """How much more the trap slots changed than the other slots."""
    M = dK.shape[0]
    mag = np.linalg.norm(dK, axis=1)
    if use_prompts:
        mag = mag + np.linalg.norm(dP.reshape(M, -1), axis=1)
    adv = np.zeros(M, dtype=bool)
    adv[slots] = True
    return float(mag[adv].mean() / (mag[~adv].mean() + 1e-12))


def cipher_features(agg: Aggregator, vec: np.ndarray):
    """Length and mean byte of the ciphertexts the server receives."""
    import tenseal as ts
    blobs = [ts.ckks_vector(agg.ctx, ch.tolist()).serialize()
             for ch in agg._chunks(vec)]
    raw = np.frombuffer(b"".join(blobs), dtype=np.uint8)
    return float(len(raw)), float(raw.mean())


def run_attack(cfg, clients_data, n_targets=200, attack_batch=8,
               warmup_rounds=5, victim=0, verbose=True) -> dict:
    rng = np.random.default_rng(cfg.seed + 777)
    task_id = 0
    cil = cfg.protocol == "cil"

    # warm-up on task 0 with plaintext aggregation
    clients = build_clients(cfg, clients_data)
    for c, cd in zip(clients, clients_data):
        c.ensure_head(task_id, len(cd.tasks[task_id].global_classes))
    K_init = clients[victim].pool.keys.copy()
    agg_plain = Aggregator(cfg, mode="plaintext")
    train_rng = np.random.default_rng(cfg.seed)
    for _ in range(warmup_rounds):
        bk = [c.pool.keys.copy() for c in clients]
        bp = [c.pool.prompts.copy() for c in clients]
        local_training(cfg, clients, clients_data, task_id, train_rng)
        ups = [np.concatenate([(c.pool.keys - bk[i]).ravel(),
                               (c.pool.prompts - bp[i]).ravel()])
               for i, c in enumerate(clients)]
        avg = agg_plain.aggregate(ups)
        ksz = cfg.pool.keys_size
        for i, c in enumerate(clients):
            c.pool.keys = bk[i] + avg[:ksz].reshape(bk[i].shape)
            c.pool.prompts = bp[i] + avg[ksz:].reshape(bp[i].shape)

    # targets: half members (train), half non-members (test)
    vd = clients_data[victim].tasks[task_id]
    half = n_targets // 2
    mem_idx = rng.choice(len(vd.X_train), half, replace=False)
    non_idx = rng.choice(len(vd.X_test), half, replace=False)
    targets = ([(vd.X_train[i], vd.y_train[i], 1) for i in mem_idx] +
               [(vd.X_test[i], vd.y_test[i], 0) for i in non_idx])

    # the attacker replaces the least used slots
    usage = np.linalg.norm(clients[victim].pool.keys - K_init, axis=1)
    trap_slots = sorted(np.argsort(usage)[: cfg.pool.N].tolist())

    agg_ckks = Aggregator(cfg, mode="ckks") if HAS_TENSEAL else None
    # With DP-SGD the attacked step is clipped and noised as well. The batch has
    # a fixed size (not Poisson): this measures the empirical effect only.
    dp = getattr(cfg, "dpsgd", None)
    use_dp = dp is not None and dp.z > 0
    dp_rng = np.random.default_rng(cfg.seed * 1000 + 555)
    selectivity = []   # share of other images in the batch hitting at least one trap
    target_hits = []   # whether the target selected all traps
    scores = {(o, d): [] for o in OBSERVATIONS for d in DEFENSES}
    labels = []

    def to_head_labels(cd, task, y):
        return _global_labels(task, y) if cil else y

    def train_mask(cd, task):
        return _mask(cd.n_classes_all, task.global_classes) if cil else None

    for ti, (q, y, is_mem) in enumerate(targets):
        labels.append(is_mem)
        K0, P0, slots = craft_pool(clients[victim].pool.keys,
                                   clients[victim].pool.prompts,
                                   q, cfg.pool.N, rng, slots=trap_slots)
        deltas = []
        for ci, (c, cd) in enumerate(zip(clients, clients_data)):
            cc = copy.deepcopy(c)
            cc.pool.keys, cc.pool.prompts = K0.copy(), P0.copy()
            cc._pool_opt = None   # fresh local optimizer every round
            task = cd.tasks[task_id]
            Xb_idx = rng.choice(len(task.X_train), attack_batch, replace=False)
            Xb = task.X_train[Xb_idx].copy()
            yb = task.y_train[Xb_idx].copy()
            if ci == victim and is_mem:
                Xb[0], yb[0] = q, y
            if ci == victim:
                sel = cc.pool.select(Xb[1:] if is_mem else Xb)
                selectivity.append(float(np.mean(
                    [len(set(r) & set(slots)) > 0 for r in sel])))
                target_hits.append(set(cc.pool.select(q[None])[0]) == set(slots))
            if use_dp:
                gc = ((dp.clip_head, dp.clip_prompt, dp.clip_key)
                      if getattr(dp, "clip_mode", "global") == "group" else None)
                cc.train_step_dpsgd(Xb, to_head_labels(cd, task, yb), task_id,
                                    train_mask(cd, task), clip=dp.clip, z_noise=dp.z,
                                    divisor=attack_batch, noise_rng=dp_rng, group_clips=gc)
            else:
                cc.train_step(Xb, to_head_labels(cd, task, yb), task_id,
                              train_mask(cd, task))
            deltas.append((cc.pool.keys - K0, cc.pool.prompts - P0))

        for d in DEFENSES:
            dcfg = copy.deepcopy(cfg.defense)
            dcfg.mode = d
            defended = []
            for dK, dP in deltas:
                k2, p2 = apply_defense(dK.ravel(), dP.ravel(), dcfg)
                defended.append((k2.reshape(dK.shape), p2.reshape(dP.shape)))
            vK, vP = defended[victim]
            aK = np.mean([k for k, _ in defended], axis=0)
            aP = np.mean([p for _, p in defended], axis=0)

            scores[("slot_plain", d)].append(slot_ratio(vK, vP, slots, True))
            scores[("slot_keys_only", d)].append(slot_ratio(vK, vP, slots, False))
            scores[("aggregate_slot", d)].append(slot_ratio(aK, aP, slots, True))
            scores[("total_norm", d)].append(
                float(np.linalg.norm(vK) + np.linalg.norm(vP)))
            if agg_ckks is not None:
                clen, byte_mean = cipher_features(
                    agg_ckks, np.concatenate([vK.ravel(), vP.ravel()]))
                scores[("ciphertext", d)].append(byte_mean)
                scores[("ciphertext_len", d)].append(clen)

        if verbose and (ti + 1) % 50 == 0:
            print(f"    targets: {ti + 1}/{len(targets)}")

    labels = np.array(labels)
    table = {}
    for (o, d), v in scores.items():
        if not v:
            continue
        v = np.array(v)
        table[f"{o}|{d}"] = {"AUC": auc_score(v, labels),
                             "Adv": advantage(v, labels)}
    return {"table": table, "n_targets": len(targets),
            "trap_slots": trap_slots,
            "false_trap_rate": float(np.mean(selectivity)),
            "target_selects_traps": float(np.mean(target_hits)),
            "attack_batch": attack_batch, "warmup_rounds": warmup_rounds,
            "protocol": cfg.protocol, "seed": cfg.seed,
            "dpsgd_z": float(dp.z) if use_dp else 0.0,
            "ciphertext_available": agg_ckks is not None}
