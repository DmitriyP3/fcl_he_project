import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import leakage_law as L  # noqa: E402
import recheck_strong as R  # noqa: E402


def _whitened_auc(X0, W, n, nref, rng, reps=30):
    a = []
    for _ in range(reps):
        i = rng.permutation(len(X0))
        M, N, Rf = X0[i[:n]], X0[i[n:2 * n]], X0[i[2 * n:2 * n + nref]]
        X = np.vstack([M, N])
        lab = np.r_[np.ones(n), np.zeros(n)].astype(int)
        a.append(L.auc((X - Rf.mean(0)) @ W @ (M.mean(0) - Rf.mean(0)), lab))
    return float(np.mean(a))


def test_pmw_matches_gaussian_and_beats_pm():
    rng = np.random.default_rng(0)
    d = 40
    scales = np.r_[np.full(4, 3.0), np.full(d - 4, 0.3)]
    draw = lambda m: rng.normal(size=(m, d)) * scales  # noqa: E731
    spec = draw(600)
    W = R.shrunk_inv(spec[:300])
    S = np.cov(spec[300:].T)
    eta = R.pmw_eta(spec[300:], W, S, seed=1)
    pool = draw(4000)
    meas = _whitened_auc(pool, W, 100, 200, rng)
    assert abs(R.pmw_predict(W, S, eta, 100, 200) - meas) < 0.04
    assert meas > L.pm_means(S, 100, 200) + 0.03         # whitening helps on an anisotropic class


def test_stats_r_rho_falls_when_r0_rises(tmp_path):
    runs = []
    for ds in ("a", "b"):
        for rg in ("n1000", "n150_noniid"):
            for s in range(4):
                runs.append({"dataset": ds, "regime": rg, "seed": s, "worst_R0_all": 0.9, "worst_R0": 0.9,
                             "worst_all": 0.75, "cal_worst": 1.0})
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"runs": runs}))
    out = R.stats_r(str(p), n_boot=50)
    assert out["RC1_supported"] and abs(out["RC2_rho"] - 0.5) < 1e-9 and abs(out["rho_old"] - 0.625) < 1e-9


def test_stats_w_keys(tmp_path):
    cells = [{"d": 384, "cls": c, "n": 50, "nref": 500, "eta": 1.0, "measured_w": 0.8, "measured_plain": 0.65,
              "pmw": 0.79, "pm": 0.64} for c in range(5)]
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"runs": [{"dataset": "x", "seed": 1, "cells": cells}]}))
    out = R.stats_w(str(p), n_boot=50)
    assert out["WC1_supported"] and out["WC2_supported"] and out["WC3_supported"]
