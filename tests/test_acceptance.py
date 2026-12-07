"""core/acceptance.py: z = 0 is the tools' rule acc_joint < acc_own - tolerance; z > 0 rejects less."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.acceptance import paired_worse  # noqa: E402


def test_z0_is_the_tools_rule_and_z_only_relaxes_it():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        n = int(rng.integers(20, 300))
        own, joint = rng.random(n) < rng.random(), rng.random(n) < rng.random()
        old = joint.mean() < own.mean() - 0.02
        assert paired_worse(own, joint, 0.02, 0.0)[0] == (own.sum() - joint.sum() > 0.02 * n)
        if abs(joint.mean() - (own.mean() - 0.02)) > 1e-9:
            assert paired_worse(own, joint, 0.02, 0.0)[0] == old
        assert paired_worse(own, joint, 0.02, 3.09)[0] <= paired_worse(own, joint, 0.02, 0.0)[0]


def test_strong_poisoning_is_rejected_at_every_z():
    own = np.r_[np.ones(80, bool), np.zeros(20, bool)]
    joint = np.r_[np.ones(15, bool), np.zeros(85, bool)]
    for z in (0.0, 1.64, 3.09):
        assert paired_worse(own, joint, 0.02, z)[0]
