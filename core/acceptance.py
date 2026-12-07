"""Hold-out acceptance of a joint model (against poisoning): a family of rules on a clinic's own labelled hold-out
images, used by experiments/holdout_rule_sim.py to measure their trade-off.

With b images that only the own-data model classifies correctly and c that only the joint one does (n images),

    reject  iff  b - c > tolerance * n + z * sqrt(b + c)

z = 0 is the rule of clinic_tool, the browser app and clinic_masked: acc_joint < acc_own - tolerance. z > 0 makes it a
one-sided paired test (McNemar's normal approximation): fewer honest joint models are rejected, but moderate
poisoning passes more often; on the development data z = 0 gave the smaller loss (tool_guard amendment 2).
"""
from __future__ import annotations

import numpy as np

Z = 3.09


def paired_worse(own_correct, joint_correct, tolerance: float = 0.02, z: float = Z):
    """(reject, info) for per-image correctness of the own-data and the joint model."""
    own = np.asarray(own_correct, dtype=bool)
    joint = np.asarray(joint_correct, dtype=bool)
    if own.shape != joint.shape or own.ndim != 1:
        raise ValueError("own_correct and joint_correct must be 1-d and of equal length")
    n = int(own.size)
    b = int(np.sum(own & ~joint))
    c = int(np.sum(joint & ~own))
    margin = float(tolerance * n + z * np.sqrt(b + c))
    info = {"n": n, "own_only": b, "joint_only": c, "margin": margin, "z": z,
            "acc_own": float(own.mean()) if n else 0.0, "acc_joint": float(joint.mean()) if n else 0.0}
    return (b - c) > margin, info
