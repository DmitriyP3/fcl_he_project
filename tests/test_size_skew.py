"""Statistics and splits of experiments/size_skew.py on synthetic scores (no GPU, no data)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import size_skew as S


def _run(folder, setup, tag, seed, p_net, rng):
    """Scores with 3 classes: the network is right on a share p_net of the images, both LDA parts always."""
    n = 60
    y = np.arange(n) % 3
    right = np.eye(3)[y] * 8.0
    net = np.where((rng.random(n) < p_net)[:, None], right, np.eye(3)[(y + 1) % 3] * 0.5)
    np.savez(os.path.join(folder, f"{setup}_stream_{tag}_fed_lr_0.01_threshold_seed_{seed}.npz"), test_y=y,
             test_clinic=np.zeros(n, int), test_task=np.arange(n) // 30, test_row=np.arange(n), test_head=net,
             test_ldap=right, test_lda_trval=right)


def test_effects_have_the_right_sign(tmp_path):
    rng = np.random.default_rng(0)
    share = {"n150": 0.5, "n150_noniid": 0.3, "n400": 0.7, "n400_noniid": 0.6, "n1000": 0.95}
    for s in S.SETS:
        for reg, p in share.items():
            for tag in S.UNITS.values():
                for seed in (1, 2, 3, 4):
                    _run(tmp_path, f"{s}_{reg}", tag, seed, p, rng)
    out = tmp_path / "o.json"
    sys.argv = ["size_skew.py", "stats", "--scores", str(tmp_path), "--seeds", "1-4", "--n-boot", "200",
                "--out", str(out)]
    S.main()
    d = json.load(open(out))
    e = d["units"]["LoRA"]["effects"]
    acc = d["units"]["LoRA"]["accuracy"]
    assert len(d["primary"]) == 8 and all(v["supported"] for v in d["primary"].values())
    assert abs(e["gain 150 even"]["pp"] - (acc["150 even"]["mixture"] - acc["150 even"]["network"])) < 1e-9
    assert abs(e["size_at_even_mix"]["pp"] - (e["gain 150 even"]["pp"] - e["gain 1000 even"]["pp"])) < 1e-9
    assert e["skew_at_150"]["pp"] > 0 and abs(acc["400 even"]["sums"] - 100) < 1e-9


def test_every_cell_of_the_queue_is_registered():
    pytest.importorskip("torch")
    dp = S.register()
    for s in S.SETS:
        for reg in S.CELLS.values():
            assert f"{s}_{reg}" in dp.SETUPS
    assert dp.SETUPS["bloodsites_n400"]["n"] == 400 and dp.SETUPS["bloodsites_n400"]["alpha"] is None
