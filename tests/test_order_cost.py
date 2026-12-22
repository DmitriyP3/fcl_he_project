"""experiments/order_cost.py: the mixed order keeps every image of every clinic, and its sums do not change."""
import copy
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import order_cost as OC  # noqa: E402


def test_mixed_order_keeps_images_and_sums():
    rng = np.random.default_rng(0)
    clients = [(SimpleNamespace(tasks=[SimpleNamespace(X_train=rng.normal(size=(8, 5)) + t, y_train=np.full(8, t))
                                       for t in range(3)]), "x") for _ in range(3)]
    mixed = OC.mix_tasks(copy.deepcopy(clients), seed=1)
    for (a, _), (b, _) in zip(clients, mixed):
        X, Z = (np.concatenate([t.X_train for t in c.tasks]) for c in (a, b))
        y, v = (np.concatenate([t.y_train for t in c.tasks]) for c in (a, b))
        assert [len(t.y_train) for t in b.tasks] == [8, 8, 8]
        assert len(set(b.tasks[0].y_train)) > 1                       # the tasks are really mixed
        key = lambda P, q: sorted(map(tuple, np.column_stack([P, q])))  # noqa: E731
        assert key(X, y) == key(Z, v)
        np.testing.assert_allclose(X.T @ X, Z.T @ Z, atol=1e-10)
