#!/usr/bin/env python3
"""Rules that combine method 1 and method 2 into the hybrid, evaluated on stored per-image scores.

experiments/deep_prompts.py --dump DIR stores, for every run of deep prompts with exchange, the
scores of four classifiers on every test and validation image:
    ridge, lda  method 2 on the frozen features (ridge regression, LDA from the encrypted sums)
    head        method 1: the cosine head trained with the prompts
    ldap        method 1 + method 2: LDA from the sums of the prompt-adapted features
A rule may use only the validation images of the clinics, and only through sums over clinics
(numbers a clinic can send through the encrypted aggregator). This script applies every rule
to every run and reports the test FAA it gives.

Rules
  gate      the pre-registered rule: best of {ridge, lda} and best of {head, ldap} by validation
            accuracy, method 1 only if it wins by z > 1 (paired, pooled over clinics)
  nll-pick  temperature-scale every classifier on the validation images (grid of temperatures,
            summed negative log-likelihood) and pick the one with the lowest validation NLL
  mix       log-linear mixture of method 2 and method 1:
                log p = (1 - w) log p_M2 + w log p_M1 (+ const),
            p_M2 = calibrated LDA on frozen features, p_M1 = geometric mean of the calibrated head
            and ldap; w from {0, 0.1, ..., 1} with the lowest summed validation NLL
  mix-r     as mix, but p_M2 is the better of calibrated ridge and LDA by validation NLL
  avg3      equal-weight log-linear mixture of calibrated lda, head and ldap (no choice at all)
  mix-r2    the rule of profile v2 (core/profile.py), fixed on development data before its
            confirmatory runs: mix-r with (a) a tie tolerance - among choices whose summed NLL is
            within 1e-6 (relative) of the lowest, the first in a fixed order is taken, so that the
            error of CKKS cannot break exact ties differently; (b) with clinics of several
            institutions, method 2 is LDA mixed between the sums of all clinics and the sums of the
            clinic's own institution ("ldac"), (1 - a) log p_lda + a log p_ldac, a by validation NLL
Each clinic sends the summed NLL for every temperature (and every w): a few dozen numbers,
one extra ciphertext.

    python experiments/hybrid_rules.py --scores results/deep_prompts/scores --pattern "seed_0"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.profile import PROFILE  # noqa: E402

# The rule of the hybrid, chosen on the development seed 0 on 17 November 2026 (highest mean FAA over
# the 19 settings, smallest worst-case loss against the gate) and fixed before the per-image scores
# of seeds 1-10 were computed. A run from scratch does not choose again.
CHOSEN = "mix-r2" if PROFILE == "v2" else "mix-r"     # v2: see mix-r2 above
TEMPS = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
WEIGHTS = np.round(np.linspace(0.0, 1.0, 11), 2)
RULES = ("gate", "nll-pick", "mix", "mix-r", "avg3", "mix-r2")
SINGLE = ("ridge", "lda", "head", "ldap")
SINGLE2 = ("ridge", "lda", "ldac", "head", "ldap")
TIE = 1e-6
# mix-r2: the scores of LDA on 384-d features are larger than on 192-d ones, so the grid of temperatures
# reaches lower (the development run hit the lowest value of TEMPS)
TEMPS2 = 2.0 ** np.arange(-6, 7)


def argmin_tol(v) -> int:
    """First position whose value is within TIE (relative) of the minimum."""
    v = np.asarray(v, dtype=np.float64)
    m = v.min()
    return int(np.nonzero(v <= m + TIE * (1.0 + abs(m)))[0][0])


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(logp, y):
    return float(-logp[np.arange(len(y)), y].sum())


def calibrate(val, y):
    """Temperature (multiplier of the scores) with the lowest summed validation NLL."""
    losses = [nll(log_softmax(val * t), y) for t in TEMPS]
    return float(TEMPS[int(np.argmin(losses))])


def faa(pred, d):
    """FAA as in the experiment: accuracy per (clinic, task) test set, averaged."""
    ok = pred == d["test_y"]
    keys = d["test_clinic"].astype(int) * 100 + d["test_task"].astype(int)
    return float(np.mean([ok[keys == k].mean() for k in np.unique(keys)]))


def z_gate(ok_b, ok_a, thr=1.0):
    """True if classifier b beats a on paired validation images by z > thr."""
    n01 = int(np.sum(~ok_a & ok_b))
    n10 = int(np.sum(ok_a & ~ok_b))
    return n01 + n10 > 0 and (n01 - n10) / np.sqrt(n01 + n10) > thr


def predict(d, rule: str = "mix-r") -> np.ndarray:
    """Test predictions of a single classifier ("ridge", "lda", "head", "ldap") or of the mix rules."""
    if rule in SINGLE or (rule == "ldac" and "test_ldac" in d):
        return d[f"test_{rule}"].argmax(1)
    if rule == "ldac":
        return d["test_lda"].argmax(1)
    if rule in ("mix-r2", "mix-r2c"):
        return mixr2_with_sums(d, lambda vs: np.sum(vs, axis=0), per_centre=rule == "mix-r2c")["pred"]
    yv = d["val_y"].astype(int)
    T = {k: calibrate(d[f"val_{k}"], yv) for k in SINGLE}
    lv = {k: log_softmax(d[f"val_{k}"] * T[k]) for k in SINGLE}
    lt = {k: log_softmax(d[f"test_{k}"] * T[k]) for k in SINGLE}
    if rule not in ("mix", "mix-r"):
        raise ValueError(rule)
    m2k = "lda" if rule == "mix" or nll(lv["lda"], yv) <= nll(lv["ridge"], yv) else "ridge"
    m1v, m1t = 0.5 * (lv["head"] + lv["ldap"]), 0.5 * (lt["head"] + lt["ldap"])
    losses = [nll(log_softmax((1 - w) * lv[m2k] + w * m1v), yv) for w in WEIGHTS]
    w = float(WEIGHTS[int(np.argmin(losses))])
    return ((1 - w) * lt[m2k] + w * m1t).argmax(1)


def mixr_with_sums(d, add) -> dict:
    """The chosen rule as the clinics run it: every number it needs is a sum over clinics.

    add(list of per-clinic vectors) must return their sum - in the experiments it is the
    encrypted aggregator (threshold CKKS with signed updates), so the server sees ciphertexts only.
    Two exchanges: (1) for every classifier and temperature the NLL of the clinic's validation images
    (len(SINGLE) * len(TEMPS) numbers); (2) the NLL of the mixture for every weight w.
    Returns the test predictions and the choices."""
    clinics = np.unique(d["val_clinic"])
    rows = [np.nonzero(d["val_clinic"] == c)[0] for c in clinics]
    yv = d["val_y"].astype(int)
    v1 = [np.array([nll(log_softmax(d[f"val_{k}"][r].astype(np.float64) * t), yv[r])
                    for k in SINGLE for t in TEMPS]) for r in rows]
    s1 = np.asarray(add(v1)).reshape(len(SINGLE), len(TEMPS))
    T = {k: float(TEMPS[int(np.argmin(s1[i]))]) for i, k in enumerate(SINGLE)}
    best = {k: float(s1[i].min()) for i, k in enumerate(SINGLE)}
    m2k = "lda" if best["lda"] <= best["ridge"] else "ridge"
    lv = {k: log_softmax(d[f"val_{k}"].astype(np.float64) * T[k]) for k in SINGLE}
    m1v = 0.5 * (lv["head"] + lv["ldap"])
    v2 = [np.array([nll(log_softmax((1 - w) * lv[m2k][r] + w * m1v[r]), yv[r]) for w in WEIGHTS]) for r in rows]
    s2 = np.asarray(add(v2))
    w = float(WEIGHTS[int(np.argmin(s2))])
    lt = {k: log_softmax(d[f"test_{k}"].astype(np.float64) * T[k]) for k in (m2k, "head", "ldap")}
    pred = ((1 - w) * lt[m2k] + w * 0.5 * (lt["head"] + lt["ldap"])).argmax(1)
    return {"pred": pred, "temps": T, "m2": m2k, "w": w, "nll_sums": (s1, s2)}


def mixr2_with_sums(d, add, per_centre: bool = False) -> dict:
    """mix-r2 as the clinics run it; every number is a sum over clinics (add = the encrypted aggregator).
    Exchanges: (1) NLL of every classifier at every temperature; (2) with several institutions only,
    NLL of the LDA mixture for every a; (3) NLL of the hybrid for every w."""
    vc = d["val_clinic"] if "val_clinic" in d else np.zeros(len(d["val_y"]), dtype=int)
    rows = [np.nonzero(vc == c)[0] for c in np.unique(vc)]
    yv = d["val_y"].astype(int)
    has_c = "val_ldac" in d
    sc = {k: (d[f"val_{k}"] if k != "ldac" or has_c else d["val_lda"]).astype(np.float64) for k in SINGLE2}
    v1 = [np.array([nll(log_softmax(sc[k][r] * t), yv[r]) for k in SINGLE2 for t in TEMPS2]) for r in rows]
    s1 = np.asarray(add(v1)).reshape(len(SINGLE2), len(TEMPS2))
    T = {k: float(TEMPS2[argmin_tol(s1[i])]) for i, k in enumerate(SINGLE2)}
    best = {k: float(s1[i][argmin_tol(s1[i])]) for i, k in enumerate(SINGLE2)}
    lv = {k: log_softmax(sc[k] * T[k]) for k in SINGLE2}
    a, s2, nll_m = 0.0, None, best["lda"]
    a_cl = np.zeros(len(rows))               # weight of the own-institution LDA for every clinic
    if has_c:
        v2 = [np.array([nll(log_softmax((1 - x) * lv["lda"][r] + x * lv["ldac"][r]), yv[r]) for x in WEIGHTS])
              for r in rows]
        if per_centre and "clinic_centre" in d:   # every institution chooses from its own clinics' sums
            cc = np.asarray(d["clinic_centre"]).astype(int)
            s2, nll_m = {}, 0.0
            for c in np.unique(cc):
                idx = np.nonzero(cc == c)[0]
                s2c = np.asarray(add([v2[i] for i in idx]))
                j = argmin_tol(s2c)
                a_cl[idx], s2[int(c)] = float(WEIGHTS[j]), s2c
                nll_m += float(s2c[j])
            a = float(np.mean(a_cl))
        else:
            s2 = np.asarray(add(v2))
            j = argmin_tol(s2)
            a, nll_m = float(WEIGHTS[j]), float(s2[j])
            a_cl[:] = a
    use_ridge = argmin_tol([nll_m, best["ridge"]]) == 1
    val_cl = np.zeros(len(yv), dtype=int)
    for i, r in enumerate(rows):
        val_cl[r] = i
    av = a_cl[val_cl][:, None]
    m2v = lv["ridge"] if use_ridge else log_softmax((1 - av) * lv["lda"] + av * lv["ldac"])
    m1v = 0.5 * (lv["head"] + lv["ldap"])
    v3 = [np.array([nll(log_softmax((1 - w) * m2v[r] + w * m1v[r]), yv[r]) for w in WEIGHTS]) for r in rows]
    s3 = np.asarray(add(v3))
    w = float(WEIGHTS[argmin_tol(s3)])
    tsc = {k: (d[f"test_{k}"] if k != "ldac" or has_c else d["test_lda"]).astype(np.float64) for k in SINGLE2}
    lt = {k: log_softmax(tsc[k] * T[k]) for k in SINGLE2}
    tc = np.asarray(d["test_clinic"]).astype(int)
    clin = np.unique(d["val_clinic"]) if "val_clinic" in d else np.array([0])
    pos = {int(c): i for i, c in enumerate(clin)}
    at = np.array([a_cl[pos.get(int(c), 0)] for c in tc])[:, None]
    m2t = lt["ridge"] if use_ridge else log_softmax((1 - at) * lt["lda"] + at * lt["ldac"])
    pred = ((1 - w) * m2t + w * 0.5 * (lt["head"] + lt["ldap"])).argmax(1)
    m2 = "ridge" if use_ridge else ("lda" if a == 0 else f"lda+own institution {a:g}")
    return {"pred": pred, "temps": T, "m2": m2, "w": w, "a": a, "nll_sums": (s1, s2, s3)}


def rule_with_sums(d, add, rule=None) -> dict:
    """The chosen rule (CHOSEN) run through sums over clinics."""
    return (mixr2_with_sums if (rule or CHOSEN) == "mix-r2" else mixr_with_sums)(d, add)


def apply_rules(d) -> dict:
    yv = d["val_y"].astype(int)
    out = {f"single:{k}": faa(d[f"test_{k}"].argmax(1), d) for k in SINGLE}
    out["oracle"] = max(out[f"single:{k}"] for k in SINGLE)
    # gate (pre-registered)
    acc = {k: float((d[f"val_{k}"].argmax(1) == yv).mean()) for k in SINGLE}
    m2 = "lda" if acc["lda"] >= acc["ridge"] else "ridge"
    m1 = "ldap" if acc["ldap"] >= acc["head"] else "head"
    ok = {k: d[f"val_{k}"].argmax(1) == yv for k in (m1, m2)}
    pick = m1 if z_gate(ok[m1], ok[m2]) else m2
    out["gate"], out["gate_pick"], out["m2_val_pick"] = out[f"single:{pick}"], pick, out[f"single:{m2}"]
    # calibrated log-probabilities
    T = {k: calibrate(d[f"val_{k}"], yv) for k in SINGLE}
    lv = {k: log_softmax(d[f"val_{k}"] * T[k]) for k in SINGLE}
    lt = {k: log_softmax(d[f"test_{k}"] * T[k]) for k in SINGLE}
    vn = {k: nll(lv[k], yv) for k in SINGLE}
    best = min(SINGLE, key=lambda k: vn[k])
    out["nll-pick"], out["nll_pick"] = out[f"single:{best}"], best
    m1v, m1t = 0.5 * (lv["head"] + lv["ldap"]), 0.5 * (lt["head"] + lt["ldap"])
    for rule, m2k in (("mix", "lda"), ("mix-r", "lda" if vn["lda"] <= vn["ridge"] else "ridge")):
        losses = [nll(log_softmax((1 - w) * lv[m2k] + w * m1v), yv) for w in WEIGHTS]
        w = float(WEIGHTS[int(np.argmin(losses))])
        out[rule] = faa(((1 - w) * lt[m2k] + w * m1t).argmax(1), d)
        out[f"{rule}_w"] = w
    out["avg3"] = faa((lt["lda"] + lt["head"] + lt["ldap"]).argmax(1), d)
    r2 = mixr2_with_sums(d, lambda vs: np.sum(vs, axis=0))
    out["mix-r2"], out["mix-r2_w"], out["mix-r2_m2"] = faa(r2["pred"], d), r2["w"], r2["m2"]
    out["mix-r2c"] = faa(mixr2_with_sums(d, lambda vs: np.sum(vs, axis=0), per_centre=True)["pred"], d)
    if "test_ldac" in d:
        out["single:ldac"] = faa(d["test_ldac"].argmax(1), d)
    out["temps"] = T
    return out


def setup_of(path):
    """("blood_n1000", 1) for the default tag in plaintext; ("blood_n1000@deep+r5", 1) for other tags;
    ("blood_n1000@deep@threshold", 1) for encrypted runs."""
    name = os.path.basename(path)
    m = re.match(r"(.+?)_stream_(.+?)_fed_lr_[0-9.e-]+_(plaintext|ckks|threshold)_seed_(\d+)\.npz$", name)
    setup, tag, crypto = m.group(1), m.group(2), m.group(3)
    key = setup if tag == "deep" else f"{setup}@{tag}"
    if crypto != "plaintext":
        key += ("@deep" if tag == "deep" else "") + f"@{crypto}"
    return key, int(m.group(4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=os.path.join("results", "deep_prompts", "scores"))
    ap.add_argument("--pattern", default="", help="only files whose name contains this text")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=None, help="JSON with the result of every rule for every run")
    a = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(os.path.join(a.scores, "*.npz"))):
        if a.pattern not in os.path.basename(f):
            continue
        s, seed = setup_of(f)
        if a.seeds is not None and seed not in a.seeds:
            continue
        res.setdefault(s, {})[seed] = apply_rules(np.load(f))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        choice = os.path.join(os.path.dirname(os.path.abspath(a.out)), "hybrid_rule_choice.json")
        if not os.path.exists(choice):
            with open(choice, "w", encoding="utf-8") as fh:
                json.dump({"chosen_rule": CHOSEN, "chosen_at": "2026-11-17T22:09",
                           "how": "development seed 0 only; see the comment at CHOSEN in experiments/hybrid_rules.py",
                           "definition": __doc__.split("mix-r")[1].split("avg3")[0].strip()}, fh, indent=1)
    cols = [f"single:{k}" for k in SINGLE] + ["oracle"] + list(RULES)
    print(f"{'setup':28s}" + "".join(f"{c.replace('single:', ''):>9s}" for c in cols))
    tot = {c: [] for c in cols}
    for s in sorted(res):
        row = {c: np.mean([r[c] for r in res[s].values()]) for c in cols}
        for c in cols:
            tot[c].append(row[c])
        print(f"{s:28s}" + "".join(f"{100 * row[c]:9.1f}" for c in cols))
    print(f"{'mean':28s}" + "".join(f"{100 * np.mean(tot[c]):9.1f}" for c in cols))
    for r in RULES:
        dl = np.array(tot[r]) - np.array(tot["single:lda"])
        dm = np.array(tot[r]) - np.array(tot["gate"])
        print(f"{r:9s} - LDA: mean {100 * dl.mean():+.2f}, worst {100 * dl.min():+.2f}, wins {int((dl > 0.0005).sum())}"
              f"/{len(dl)};  - gate: mean {100 * dm.mean():+.2f}, worst {100 * dm.min():+.2f}")


if __name__ == "__main__":
    main()
