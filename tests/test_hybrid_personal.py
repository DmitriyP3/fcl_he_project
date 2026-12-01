"""Personal choice between the hybrid and the clinic's own model (experiments/hybrid_personal.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

from hybrid_personal import choose_w, log_softmax, personal  # noqa: E402


def _onehot_scores(y, K, right):
    S = np.full((len(y), K), -5.0)
    S[np.arange(len(y)), np.where(right, y, (y + 1) % K)] = 5.0
    return log_softmax(S)


def test_choose_w_prefers_better_source_and_ties_go_to_exchange():
    y = np.arange(20) % 4
    good, bad = _onehot_scores(y, 4, np.ones(20, bool)), _onehot_scores(y, 4, np.zeros(20, bool))
    assert choose_w(good, bad, y) < 0.5           # own model right, hybrid wrong: mostly own (ties: larger w)
    assert choose_w(bad, good, y) == 1.0          # hybrid right: take it
    assert choose_w(good, good, y) == 1.0         # tie: the exchange


def test_personal_per_clinic():
    rng = np.random.default_rng(0)
    K, n = 3, 60
    y = rng.integers(0, K, n)
    cl = np.repeat([0, 1], n // 2)
    right_h = cl == 1                              # the hybrid is right only for clinic 1
    hyb = np.where(right_h[:, None], _onehot_scores(y, K, np.ones(n, bool)), _onehot_scores(y, K, np.zeros(n, bool)))
    d = {"test_y": y, "test_clinic": cl, "test_task": np.zeros(n, int),
         "test_ldaf": hyb, "test_head": hyb, "test_ldap": hyb,
         "val_y": y, "val_clinic": cl, "val_ldaf": hyb, "val_head": hyb, "val_ldap": hyb}
    own = _onehot_scores(y, K, cl == 0)            # the own model is right only for clinic 0
    f_p, ws, f_mix, f_own = personal(d, own, own)
    assert ws[0] < 0.5 and ws[1] == 1.0
    assert f_p == 1.0 and f_mix == 0.5 and f_own == 0.5
