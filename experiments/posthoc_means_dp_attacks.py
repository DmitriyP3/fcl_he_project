"""Post hoc (after review 10): every variant of the tracing attack of the shared-means confirmation, per run.

The confirmation (experiments/confirm_means_dp.py, protocol confirm_means_dp_protocol.json) stored per run only the
AUC and TPR at 1 % FPR of the primary attack (whitening with shrinkage 0.5); of the unwhitened attack it stored the
mean per setting. This script reruns the confirmation unchanged for the cells of the protection criterion (eps 1,
thirty and fifty clinics, space c384; the noise is drawn from the same generators, so the releases are identical)
and records the scores of every attack variant through the AUC function, so that the criterion can be evaluated for
each variant: mean AUC, the upper end of its 95 % bootstrap interval over runs, mean TPR at 1 % FPR. It also gives
the AUC that the guarantee permits to an attacker who knows every other member of the sum, Phi(1 / (sqrt 2 sigma_C))
for unit-norm features (the shift a member adds to the class sum, against the noise of the difference of two noisy
sums).

    python experiments/posthoc_means_dp_attacks.py --out results/deep_prompts/posthoc_means_dp_attacks.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 111)))
    ap.add_argument("--n-boot", type=int, default=20000)
    a = ap.parse_args()
    import confirm_means_dp as CD
    import hybrid_privacy as HP
    from prompt_privacy import tpr_at

    from core.dp_accountant import noise_for_epsilon
    calls, quiet = [], [False]
    auc0, perm0 = HP.auc_fast, HP.worst_auc_perm

    def rec_auc(score, lab):
        if not quiet[0]:
            calls.append((np.asarray(score).copy(), np.asarray(lab).copy()))
        return auc0(score, lab)

    def perm_quiet(*args, **kw):          # the permutation test calls auc_fast too: not recorded
        quiet[0] = True
        try:
            return perm0(*args, **kw)
        finally:
            quiet[0] = False
    HP.auc_fast, HP.worst_auc_perm = rec_auc, perm_quiet
    tmp = a.out + ".rerun.json"
    sys.argv = ["confirm_means_dp.py", "--test", "fresh6", "--regimes", "n150_noniid_c30", "n150_noniid_c50",
                "--spaces", "c384", "--eps", "1", "--n-perm", "10", "--seeds", *map(str, a.seeds), "--out", tmp]
    CD.main()
    rerun = json.load(open(tmp, encoding="utf-8"))
    # per run and budget the attack calls auc_fast for w0.5, w0.1, plain (in that order) for eps None, then eps 1
    names = ("w0.5", "w0.1", "plain")
    per = len(names) * 2
    assert len(calls) % per == 0
    keys = [k for k in rerun["per_setting"]]
    runs_per_key = len(a.seeds)
    assert len(calls) == per * runs_per_key * len(keys), (len(calls), keys)
    out = {"note": __doc__.split("\n\n")[0], "cells": {}}
    rng = np.random.default_rng(0)
    z = noise_for_epsilon(1.0, 1, CD.DELTA, 1.0)
    s_c = CD.budget(z, "c384")[0]
    out["oracle_auc_bound"] = 0.5 * (1.0 + math.erf(1.0 / (math.sqrt(2.0) * s_c) / math.sqrt(2.0)))
    out["sigma_c"] = s_c
    regs = sorted({k.split("_", 1)[1] for k in keys})
    for reg in regs:
        idx = [i for i, k in enumerate(keys) if k.split("_", 1)[1] == reg]
        cell = {}
        for j, nm in enumerate(names):
            aucs, tprs = [], []
            for i in idx:
                for r in range(runs_per_key):
                    base = (i * runs_per_key + r) * per + len(names)       # the eps 1 block of this run
                    sc, lab = calls[base + j]
                    aucs.append(auc0(sc, lab))
                    tprs.append(float(tpr_at(sc, lab)))
            aucs = np.array(aucs)
            bs = np.array([aucs[rng.integers(0, len(aucs), len(aucs))].mean() for _ in range(a.n_boot)])
            cell[nm] = {"auc_mean": float(aucs.mean()), "auc_ci95_hi": float(np.percentile(bs, 97.5)),
                        "tpr1_mean": float(np.mean(tprs)), "runs": int(len(aucs)),
                        "criterion_met": bool(np.percentile(bs, 97.5) <= 0.53 and np.mean(tprs) <= 0.02)}
        out["cells"][reg] = cell
        print(reg, {k: (round(v["auc_mean"], 4), round(v["auc_ci95_hi"], 4), round(v["tpr1_mean"], 4),
                        v["criterion_met"]) for k, v in cell.items()}, flush=True)
    # the primary scores must reproduce the confirmation exactly
    conf = json.load(open(os.path.join(os.path.dirname(a.out), "confirm_means_dp.json"), encoding="utf-8"))
    for k in keys:
        mine = rerun["per_setting"][k]["c384"]["attack"]["1"]["auc_runs"]
        assert np.allclose(mine, conf["per_setting"][k]["c384"]["attack"]["1"]["auc_runs"][:len(mine)]), k
    out["reproduces_confirmation"] = True
    print("oracle bound", round(out["oracle_auc_bound"], 4), "sigma_C", round(s_c, 3))
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
