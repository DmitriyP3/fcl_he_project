#!/usr/bin/env python3
"""What to decrypt, post hoc (review 11): a stronger attack on the released classifiers (R1).

The pre-specified attacks of experiments/decrypt_model_privacy.py calibrate the loss of a candidate with models fitted
on the attacker's OWN images only. A reviewer showed that an attacker with public images of the modality does better:
offline LiRA (Carlini et al., 2022) with shadow LDA models fitted on the attacker's own images plus public images
drawn with the class counts that the protocol releases (N_t minus its own counts).

This script reruns every federation of decrypt_model_privacy.run (same seeds, same members and non-members; the AUCs
of the pre-specified attacks are checked against results/deep_prompts/decrypt_model.json) and adds
    lira_pub        (mean shadow loss - loss) / sd, final model T
    lira_pub_logit  the same on the logit-scaled confidence log(exp(loss) - 1) (the usual LiRA statistic)
    drop_calib      the loss drop between the models after T-1 and T, calibrated by the same drop of shadow pairs
    combo_calib     z(lira_pub) + z(drop_calib)
with N_SHADOW shadow pairs. Public images: the pool images no clinic holds, minus the non-member candidates.

R0 view contains the decrypted sums and therefore every released model, so the strong worst case of R0 is the
maximum over the R0 attacks and every R1 attack:  worst_R0_strong = max(worst_R0, worst_R1_strong).
rho_strong = (worst_R1_strong - 1/2) / (worst_R0_strong - 1/2). Permutation p and TPR at 1 % FPR as in the original.

    FCL_PROFILE=v2 python experiments/decrypt_model_lira.py --out results/deep_prompts/decrypt_model_lira.json
    python experiments/decrypt_model_lira.py --stats results/deep_prompts/decrypt_model_lira.json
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

import decrypt_model_privacy as D  # noqa: E402
import means_privacy as M  # noqa: E402

from core.analytic import lda_weights  # noqa: E402

N_SHADOW = 32
NEW_ATTACKS = ("lira_pub", "lira_pub_logit", "drop_calib", "combo_calib")


def original_scores(F, y, K, nc, ni, nonid, newcls, seed):
    """Run decrypt_model_privacy.run unchanged and capture the score vector of every attack (the first auc calls)."""
    calls = []
    orig = D.auc

    def rec(score, lab):
        calls.append((np.asarray(score), np.asarray(lab)))
        return orig(score, lab)

    D.auc = rec
    try:
        out = D.run(F, y, K, nc, ni, nonid, newcls, seed, n_perm=1)
    finally:
        D.auc = orig
    keys = [k for k in out if k in D.R0_ATTACKS + D.R1_MODEL_ATTACKS + D.R1_MASK_ATTACKS
            or k.startswith("trace_oracle")]
    # the dict comprehension scores the attacks in insertion order of sc; trace_oracle_* are among them
    n_sc = len([k for k in out if not k.startswith(("worst", "tpr1", "members", "masked"))])
    scores = {}
    names = [k for k in out][:n_sc]
    for k, (s, _) in zip(names, calls[:n_sc]):
        scores[k] = s
    lab = calls[0][1]
    assert set(keys) <= set(scores), "score capture failed"
    return out, scores, lab


def shadow_scores(F, y, K, nc, ni, nonid, newcls, seed, n_shadow=N_SHADOW):
    """The federation of D.run rebuilt (same rng calls) and the shadow-calibrated scores of the candidates."""
    rng = np.random.default_rng(seed)
    clinics = D.make_fed(y, nc, ni, nonid, rng, K)
    if newcls:
        groups = np.array_split(np.random.default_rng(1000 + seed).permutation(K), D.TASKS)
        T = [[c[np.isin(y[c], g)] for g in groups] for c in clinics]
    else:
        T = [np.array_split(c, D.TASKS) for c in clinics]
    pool = np.setdiff1d(np.arange(len(y)), np.concatenate(clinics))
    a_ = nc - 1
    mem_all = np.concatenate([T[j][-1] for j in range(a_)])
    mem, non = M.matched_candidates(mem_all, y[mem_all], pool, y[pool], np.random.default_rng(7000 + seed))
    Fc, yc = np.concatenate([F[mem], F[non]]), np.concatenate([y[mem], y[non]])
    lab = np.r_[np.ones(len(mem)), np.zeros(len(non))].astype(int)

    def model(idx):
        return lda_weights(*D.sums(F[idx], y[idx], K), shrink=D.SHRINK)

    allidx = np.concatenate(clinics)
    prev = np.concatenate([np.concatenate(T[i][:-1]) for i in range(nc)])
    l3, l2 = D.ce(Fc, yc, *model(allidx)), D.ce(Fc, yc, *model(prev))
    own = np.concatenate(T[a_])
    own_prev = np.concatenate(T[a_][:-1])
    N3, No = np.bincount(y[allidx], minlength=K), np.bincount(y[own], minlength=K)
    N2, No2 = np.bincount(y[prev], minlength=K), np.bincount(y[own_prev], minlength=K)
    public = np.setdiff1d(pool, non)
    pr = np.random.default_rng(55_000 + seed)

    def draw(counts):
        out = []
        for k in range(K):
            pk = public[y[public] == k]
            c = int(min(counts[k], len(pk)))
            if c > 0:
                out.append(pr.choice(pk, c, replace=False))
        return np.concatenate(out) if out else np.zeros(0, int)

    S3, Sd = [], []
    for _ in range(n_shadow):
        s3 = D.ce(Fc, yc, *model(np.concatenate([own, draw(N3 - No)])))
        s2 = D.ce(Fc, yc, *model(np.concatenate([own_prev, draw(N2 - No2)])))
        S3.append(s3)
        Sd.append(s2 - s3)
    S3, Sd = np.minimum(np.array(S3), 50.0), np.array(Sd)

    def logit(v):
        return np.log(np.expm1(np.clip(v, 1e-12, 50.0)))

    L3, LS = logit(l3), logit(S3)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)  # noqa: E731
    sc = {"lira_pub": (S3.mean(0) - l3) / (S3.std(0) + 1e-6),
          "lira_pub_logit": (LS.mean(0) - L3) / (LS.std(0) + 1e-6),
          "drop_calib": ((l2 - l3) - Sd.mean(0)) / (Sd.std(0) + 1e-6)}
    sc["combo_calib"] = z(sc["lira_pub"]) + z(sc["drop_calib"])
    short = int(sum(np.maximum(N3 - No - np.bincount(y[public], minlength=K), 0)))
    return sc, lab, short


def run(F, y, K, regime, seed, n_perm=500):
    from prompt_privacy import tpr_at
    nc, ni, nonid, newcls = D.REGIMES[regime]
    out, sc, lab = original_scores(F, y, K, nc, ni, nonid, newcls, seed)
    new, lab2, short = shadow_scores(F, y, K, nc, ni, nonid, newcls, seed)
    assert np.array_equal(lab, lab2), "candidates differ from the original run"
    r = {k: out[k] for k in ("worst_R0", "worst_R1", "worst_R1_nomask", "worst_R1_p", "tpr1_worst_R0",
                             "tpr1_worst_R1", "members", "loss", "lira")}
    for k, v in new.items():
        r[k] = D.auc(v, lab)
    r["shadow_images_short"] = short
    counted = list(D.R1_MODEL_ATTACKS + D.R1_MASK_ATTACKS) + list(NEW_ATTACKS)
    allsc = {**{k: sc[k] for k in D.R1_MODEL_ATTACKS + D.R1_MASK_ATTACKS}, **new}
    r["worst_R1_strong"] = max(D.auc(allsc[k], lab) for k in counted)
    r["top_R1_strong"] = max(counted, key=lambda k: D.auc(allsc[k], lab))
    r["worst_R0_strong"] = max(r["worst_R0"], r["worst_R1_strong"])
    r["tpr1_worst_R1_strong"] = float(max(tpr_at(allsc[k], lab) for k in counted))
    prng = np.random.default_rng(40_000 + seed)
    null = [max(D.auc(allsc[k], p_) for k in counted) for p_ in (prng.permutation(lab) for _ in range(n_perm))]
    r["worst_R1_strong_p"] = float((1 + np.sum(np.array(null) >= r["worst_R1_strong"] - 1e-12)) / (n_perm + 1))
    return r


def stats(path, n_boot=5000):
    res = json.load(open(path, encoding="utf-8"))
    runs = res["runs"]
    sett = {}
    for r in runs:
        sett.setdefault((r["dataset"], r["regime"]), []).append(r)
    prim = {k: v for k, v in sett.items() if k[1] in D.PRIMARY}
    rng = np.random.default_rng(0)

    def boot(fn, which=prim):
        vals = np.array([np.mean([fn(r) for r in v]) for v in which.values()])
        bs = [np.mean([np.mean([fn(v[i]) for i in rng.integers(0, len(v), len(v))]) for v in which.values()])
              for _ in range(n_boot)]
        return float(vals.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]

    rho = lambda r: (r["worst_R1"] - 0.5) / max(r["worst_R0"] - 0.5, 1e-3)  # noqa: E731
    rho_s = lambda r: (r["worst_R1_strong"] - 0.5) / max(r["worst_R0_strong"] - 0.5, 1e-3)  # noqa: E731
    out = {"runs": len(runs), "primary_settings": len(prim)}
    out["rho_prespecified"], out["rho_prespecified_ci95"] = boot(rho)
    out["rho_strong"], out["rho_strong_ci95"] = boot(rho_s)
    out["rho_strong_below_half"] = bool(out["rho_strong_ci95"][1] < 0.5)
    out["lower_in_R1_strong"] = int(sum(r["worst_R1_strong"] < r["worst_R0_strong"] for v in prim.values() for r in v))
    out["primary_runs"] = int(sum(len(v) for v in prim.values()))
    out["worst_R1_strong_mean"] = float(np.mean([np.mean([r["worst_R1_strong"] for r in v]) for v in prim.values()]))
    out["worst_R0_strong_mean"] = float(np.mean([np.mean([r["worst_R0_strong"] for r in v]) for v in prim.values()]))
    out["max_single_run_R1_strong"] = float(max(r["worst_R1_strong"] for r in runs))
    per_reg = {}
    for rg in D.REGIMES:
        v = [r for r in runs if r["regime"] == rg]
        if not v:
            continue
        dsm = {}
        for r in v:
            dsm.setdefault(r["dataset"], []).append(r)
        m = lambda k, dsm=dsm: float(np.mean([np.mean([r[k] for r in x]) for x in dsm.values()]))  # noqa: E731
        per_reg[rg] = {"R0": m("worst_R0"), "R0_strong": m("worst_R0_strong"), "R1": m("worst_R1"),
                       "R1_strong": m("worst_R1_strong"),
                       "R1_strong_lo": float(min(np.mean([r["worst_R1_strong"] for r in x]) for x in dsm.values())),
                       "R1_strong_hi": float(max(np.mean([r["worst_R1_strong"] for r in x]) for x in dsm.values())),
                       "R1_strong_max_run": float(max(r["worst_R1_strong"] for r in v)),
                       "tpr1_R1": m("tpr1_worst_R1"), "tpr1_R1_strong": m("tpr1_worst_R1_strong"),
                       "rho": float(np.mean([np.mean([rho(r) for r in x]) for x in dsm.values()])),
                       "rho_strong": float(np.mean([np.mean([rho_s(r) for r in x]) for x in dsm.values()])),
                       "p_below_005": int(sum(r["worst_R1_strong_p"] < 0.05 for r in v)), "runs": len(v),
                       "lira_better_runs": int(sum(r["worst_R1_strong"] > r["worst_R1"] + 1e-12 for r in v)),
                       "datasets": len(dsm)}
    out["per_regime"] = per_reg
    with open(os.path.splitext(path)[0] + "_stats.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_regime"}, indent=1))
    for k, v in per_reg.items():
        print(f"{k:16s} R0 {v['R0']:.3f}/{v['R0_strong']:.3f}  R1 {v['R1']:.3f} -> {v['R1_strong']:.3f} "
              f"({v['R1_strong_lo']:.2f}-{v['R1_strong_hi']:.2f}, max {v['R1_strong_max_run']:.2f})  rho "
              f"{v['rho']:.2f} -> {v['rho_strong']:.2f}  TPR {v['tpr1_R1']:.2f}->{v['tpr1_R1_strong']:.2f}  "
              f"p<.05 {v['p_below_005']}/{v['runs']}  stronger {v['lira_better_runs']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(D.DATASETS))
    ap.add_argument("--regimes", nargs="+", default=list(D.REGIMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(201, 211)))
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--out")
    ap.add_argument("--stats")
    a = ap.parse_args()
    if a.stats:
        stats(a.stats)
        return
    ref = {(r["dataset"], r["regime"], r["seed"]): r
           for r in json.load(open(os.path.join(ROOT, "results", "deep_prompts", "decrypt_model.json")))["runs"]}
    runs, skipped = [], []
    if a.out and os.path.exists(a.out):
        prev = json.load(open(a.out, encoding="utf-8"))
        runs, skipped = prev["runs"], prev["skipped"]
    done = {(r["dataset"], r["regime"], r["seed"]) for r in runs} | {(s["dataset"], s["regime"], s["seed"])
                                                                       for s in skipped}
    for flag in a.datasets:
        F, y = D.features(flag)
        K = int(y.max()) + 1
        for rg in a.regimes:
            for seed in a.seeds:
                if (flag, rg, seed) in done:
                    continue
                try:
                    r = run(F, y, K, rg, seed, a.n_perm)
                except ValueError as e:
                    skipped.append({"dataset": flag, "regime": rg, "seed": seed, "why": str(e)})
                    continue
                o = ref.get((flag, rg, seed))
                dev = None
                if o is not None:          # same federation as the confirmed run
                    # amendments 1-2: tolerance 1e-3 instead of 1e-12: near-tied scores of the rank-combined attack
                    # can fall in another order (one pair of 100 x 200 scores moves the AUC by 5e-5); the largest
                    # deviation is recorded
                    dev = max(abs(o[k] - r[k]) for k in ("worst_R0", "worst_R1", "loss", "lira"))
                    assert dev < 1e-3, (flag, rg, seed, dev)
                r.update(dataset=flag, regime=rg, seed=seed, same_as_confirmed=o is not None, dev_from_confirmed=dev)
                runs.append(r)
                print(f"{flag} {rg} {seed}: R1 {r['worst_R1']:.3f} -> {r['worst_R1_strong']:.3f} "
                      f"({r['top_R1_strong']}), R0 {r['worst_R0_strong']:.3f}, p {r['worst_R1_strong_p']:.3f}",
                      flush=True)
                with open(a.out, "w", encoding="utf-8") as fh:
                    json.dump({"runs": runs, "skipped": skipped, "n_shadow": N_SHADOW}, fh, indent=1)
    stats(a.out)


if __name__ == "__main__":
    main()
