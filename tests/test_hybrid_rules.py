"""The hybrid rules work on stored per-image scores (experiments/hybrid_rules.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import hybrid_rules as H  # noqa: E402


def _fake(seed=0, n_val=120, n_test=300, K=4, quality=None):
    """Scores of four classifiers: each is the one-hot label plus noise of its own strength."""
    rng = np.random.default_rng(seed)
    quality = quality or {"ridge": 1.0, "lda": 1.5, "head": 2.5, "ldap": 2.0}
    d = {"val_y": rng.integers(0, K, n_val), "test_y": rng.integers(0, K, n_test),
         "test_clinic": np.repeat(np.arange(3), n_test // 3), "test_task": np.tile(np.arange(3), n_test // 3)}
    for split, n in (("val", n_val), ("test", n_test)):
        for k, q in quality.items():
            d[f"{split}_{k}"] = q * np.eye(K)[d[f"{split}_y"]] + rng.normal(0, 1.0, (n, K))
    return d


def test_faa_is_mean_over_clinic_task_groups():
    d = _fake()
    pred = d["test_y"].copy()
    pred[: 50] = (pred[: 50] + 1) % 4
    keys = d["test_clinic"] * 100 + d["test_task"]
    want = np.mean([(pred == d["test_y"])[keys == k].mean() for k in np.unique(keys)])
    assert abs(H.faa(pred, d) - want) < 1e-12


def test_predict_agrees_with_apply_rules():
    d = _fake(1)
    r = H.apply_rules(d)
    for rule in ("mix", "mix-r"):
        assert abs(H.faa(H.predict(d, rule), d) - r[rule]) < 1e-12
    for k in H.SINGLE:
        assert abs(H.faa(H.predict(d, k), d) - r[f"single:{k}"]) < 1e-12


def test_mix_falls_back_to_method_2_when_method_1_is_useless():
    """Method 1 scores are pure noise: the validation NLL must choose w = 0 (method 2 alone)."""
    d = _fake(2, n_val=400, quality={"ridge": 1.0, "lda": 3.0, "head": 0.0, "ldap": 0.0})
    r = H.apply_rules(d)
    assert r["mix-r_w"] <= 0.1
    assert r["mix-r"] >= r["single:lda"] - 0.02


def test_mix_uses_method_1_when_it_is_better():
    d = _fake(3, n_val=400, quality={"ridge": 0.5, "lda": 0.8, "head": 3.0, "ldap": 3.0})
    r = H.apply_rules(d)
    assert r["mix-r_w"] >= 0.6
    assert r["mix-r"] > r["single:lda"]


def test_nll_sums_over_clinics_equal_pooled_nll():
    """The rule needs only sums over clinics: the pooled NLL is the sum of the clinics' NLL."""
    d = _fake(4)
    lp = H.log_softmax(d["val_lda"])
    parts = np.array_split(np.arange(len(d["val_y"])), 3)
    assert abs(sum(H.nll(lp[p], d["val_y"][p]) for p in parts) - H.nll(lp, d["val_y"])) < 1e-9


def test_rule_from_sums_over_clinics_equals_the_pooled_rule():
    """As the clinics run it (only sums over clinics), the rule chooses exactly what the pooled rule does."""
    d = _fake(5, n_val=150)
    d["val_clinic"] = np.repeat(np.arange(3), 50)
    a = H.mixr_with_sums(d, lambda vs: np.sum(vs, axis=0))
    assert (a["pred"] == H.predict(d, "mix-r")).all()


def test_confirmatory_test_images_are_disjoint_from_the_development_ones():
    pytest = __import__("pytest")
    dp = pytest.importorskip("deep_prompts")
    dev = np.random.default_rng(0).choice(5000, 800, replace=False)
    conf = dp._confirm_pick(5000, 800, 800)
    assert len(conf) == 800 and len(np.intersect1d(dev, conf)) == 0
    small = dp._confirm_pick(1000, 800, 800)          # fewer images left than asked
    assert len(small) == 200 and len(np.intersect1d(np.random.default_rng(0).choice(1000, 800, replace=False),
                                                     small)) == 0


def test_mix_r2_with_ties_and_without_institutions():
    """mix-r2 without own-institution scores is mix-r up to exact ties, and a tie does not depend on
    an error of 1e-9 in the sums (the tie tolerance)."""
    d = _fake(4, n_val=300)
    a = H.mixr2_with_sums(d, lambda vs: np.sum(vs, axis=0))
    b = H.mixr2_with_sums(d, lambda vs: np.sum(vs, axis=0) + 1e-9)
    assert (a["pred"] == b["pred"]).all() and a["a"] == 0.0
    assert abs(H.faa(a["pred"], d) - H.apply_rules(d)["mix-r"]) < 0.02
    v = np.array([3.0, 3.0 + 1e-9, 2.0 + 1e-12, 2.0])
    assert H.argmin_tol(v) == 2


def test_mix_r2_uses_own_institution_lda_when_it_is_better():
    d = dict(_fake(5, n_val=400, quality={"ridge": 0.5, "lda": 0.5, "head": 0.0, "ldap": 0.0}))
    rng = np.random.default_rng(5)
    for split in ("test", "val"):
        y = d[f"{split}_y"].astype(int)
        s = rng.standard_normal(d[f"{split}_lda"].shape)
        s[np.arange(len(y)), y] += 3.0
        d[f"{split}_ldac"] = s.astype(np.float32)
    r = H.mixr2_with_sums(d, lambda vs: np.sum(vs, axis=0))
    assert r["a"] >= 0.6
    assert H.faa(r["pred"], d) > H.faa(d["test_lda"].argmax(1), d) + 0.1
