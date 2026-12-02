"""Helpers of experiments/deep_prompts.py and prompt_privacy.py that need no GPU."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import deep_prompts as dp  # noqa: E402
import prompt_privacy as pp  # noqa: E402

from core.analytic import build_single_specialty  # noqa: E402


def _run(val, val_lda=0.0):
    return {"val_acc": val, "val_acc_lda": val_lda}


def test_choose_config_takes_best_mean_validation_over_medmnist():
    pilot = {
        "blood_n1000|stream|deep|fed|lr=0.001|plaintext|seed=0": _run(0.80),
        "blood_n1000|stream|deep|fed|lr=0.01|plaintext|seed=0": _run(0.90),
        "path_n1000|stream|deep|fed|lr=0.001|plaintext|seed=0": _run(0.85),
        "path_n1000|stream|deep|fed|lr=0.01|plaintext|seed=0": _run(0.70),
        "path_n1000|stream|deep+ilda|fed|lr=0.01|plaintext|seed=0": _run(0.60, 0.99),
        # an independent dataset must not take part in the choice
        "kather_n1000|stream|deep|fed|lr=0.01|plaintext|seed=0": _run(1.0),
    }
    lr, init, rounds, info = dp.choose_config(pilot, "organ_n1000", "deep", "fed")
    # lr=0.001: (0.80 + 0.85) / 2 = 0.825; lr=0.01: (0.90 + 0.70) / 2 = 0.80;
    # the LDA start was run on one dataset only and is not compared with complete rows
    assert (lr, init, rounds) == (0.001, None, dp.ROUNDS)      # tags without +r: the default rounds
    assert info["datasets"] == 2


def test_choose_config_fallbacks():
    pilot = {"blood_n1000|stream|deep|fed|lr=0.003|plaintext|seed=0": _run(0.9),
             "blood_n1000|stream|deep+ilda|fed|lr=0.003|plaintext|seed=0": _run(0.5, 0.95)}
    # n400 has no pilot: the n1000 regime is used; the better classifier decides
    assert dp.choose_config(pilot, "blood_n400", "deep", "fed")[:3] == (0.003, "lda", dp.ROUNDS)
    # no local runs: the rate of the exchange mode
    assert dp.choose_config(pilot, "blood_n1000", "deep", "local")[0] == 0.003
    # the pool takes the rate of deep prompts, LoRA must have a pilot of its own
    assert dp.choose_config(pilot, "blood_n1000", "pool", "fed")[0] == 0.003
    with pytest.raises(SystemExit):
        dp.choose_config(pilot, "blood_n1000", "lora", "fed")


def test_validation_rows_follow_the_class_mix_and_do_not_overlap():
    rng = np.random.default_rng(0)
    ytr, yte = rng.integers(0, 4, 900), rng.integers(0, 4, 200)
    cds = build_single_specialty(None, "x", 1, 3, 150, 3, 0.3,
                                 arrays=(np.arange(900)[:, None], ytr, np.arange(200)[:, None], yte),
                                 incremental="data")
    yval = rng.integers(0, 4, 400)
    rows = dp.val_rows([(cd, "x") for cd in cds], yval, seed=1)
    assert len(np.unique(np.concatenate(rows))) == sum(len(r) for r in rows)
    for cd, r in zip(cds, rows):
        counts = sum(np.bincount(np.asarray(t.global_classes)[t.y_train], minlength=4) for t in cd.tasks)
        assert np.array_equal(np.bincount(yval[r], minlength=4), np.round(0.2 * counts).astype(int))


def test_setups_cover_all_sizes_and_independent_data():
    assert dp.SETUPS["kather_n150_noniid"] == {"kind": "single", "flag": "kather2016", "n": 150, "alpha": 0.3}
    assert dp.regime("blood_n150_noniid") == "n150_noniid"
    assert set(dp.DEFAULT_SETUPS) <= set(dp.SETUPS)


def test_tpr_at_low_false_positive_rate_and_class_matching():
    labels = np.r_[np.ones(100), np.zeros(1000)].astype(int)
    scores = np.r_[np.full(100, 2.0), np.linspace(0, 1, 1000)]
    assert pp.tpr_at(scores, labels) == 1.0                      # separable
    assert pp.tpr_at(np.zeros(1100), labels) == 0.0              # no signal
    rng = np.random.default_rng(0)
    y_mem, y_pool = np.r_[np.zeros(30), np.ones(10)].astype(int), rng.integers(0, 3, 500)
    rows = pp.class_matched(y_mem, y_pool, rng)
    assert np.array_equal(np.bincount(y_pool[rows], minlength=3), [30, 10, 0])


def test_choose_config_selects_the_number_of_rounds():
    pilot = {"blood_n150_noniid|stream|deep|fed|lr=0.003|plaintext|seed=0": _run(0.70, 0.72),
             "blood_n150_noniid|stream|deep+r3|fed|lr=0.003|plaintext|seed=0": _run(0.40, 0.80),
             "blood_n150_noniid|stream|deep+ilda+r3|fed|lr=0.01|plaintext|seed=0": _run(0.75, 0.78)}
    assert dp.parse_tag("deep+la+ilda+r3") == ("deep+la", "lda", 3)
    # the short run wins through LDA on the prompt features
    assert dp.choose_config(pilot, "blood_n150_noniid", "deep", "fed")[:3] == (0.003, None, 3)
    # a fixed number of rounds restricts the comparison; an unknown one falls back to 15
    assert dp.choose_config(pilot, "blood_n150_noniid", "deep", "fed", rounds=15)[:3] == (0.003, None, 15)
    assert dp.choose_config(pilot, "blood_n150_noniid", "deep", "fed", rounds=7)[:3] == (0.003, None, 7)


def test_holdout_split_gives_non_members_from_the_same_clinic_task_and_classes():
    rng = np.random.default_rng(0)
    ytr, yte = rng.integers(0, 4, 900), rng.integers(0, 4, 200)
    cds = build_single_specialty(None, "x", 1, 3, 150, 3, 0.3,
                                 arrays=(np.arange(900)[:, None], ytr, np.arange(200)[:, None], yte),
                                 incremental="data")
    clients = [(cd, "x") for cd in cds]
    new, (rows, y, owner) = pp.holdout_split(clients, 2, seed=5)
    assert all(a.tasks[2].X_train.shape[0] > 0 for a, _ in clients)          # inputs are not changed
    for i, ((old, _), (cd, _)) in enumerate(zip(clients, new)):
        for t in range(3):
            o, n = old.tasks[t], cd.tasks[t]
            if t < 2 or i == len(clients) - 1:                                # other tasks, the attacker
                assert np.array_equal(o.X_train, n.X_train)
                continue
            kept, held = n.X_train[:, 0], rows[owner == i]
            assert not set(kept) & set(held)                                   # disjoint
            assert sorted(np.r_[kept, held]) == sorted(o.X_train[:, 0])       # a partition of the task
            gk = np.asarray(n.global_classes)[n.y_train]
            assert np.array_equal(ytr[held], y[owner == i])                    # labels of the held images
            ck, ch = np.bincount(gk, minlength=4), np.bincount(y[owner == i], minlength=4)
            assert np.all((ck - ch >= 0) & (ck - ch <= 1))                     # same class mix, odd -> train
    again = pp.holdout_split(clients, 2, seed=5)[1]
    assert np.array_equal(again[0], rows)                                      # reproducible
