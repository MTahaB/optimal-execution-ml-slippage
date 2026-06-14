"""Constraints for the execution optimizer.

* Completion (equality): ``sum_t x_t = Q`` -- the whole order is executed.
* Box: ``0 <= x_t <= rho * V_t`` -- no shorting a buy slice and never exceed the
  maximum participation of expected volume in a bucket.

The deadline is implicit: ``x`` has exactly ``n_buckets`` entries, so everything
must be done by the final bucket.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint


def participation_caps(V: np.ndarray, max_participation: float) -> np.ndarray:
    """Per-bucket upper bound on shares: ``rho * V_t``."""
    return max_participation * np.asarray(V, dtype=float)


def build_bounds(V: np.ndarray, max_participation: float) -> list[tuple[float, float]]:
    caps = participation_caps(V, max_participation)
    return [(0.0, float(u)) for u in caps]


def completion_constraint(n_buckets: int, Q: float) -> LinearConstraint:
    """``sum(x) == Q`` as a SciPy linear constraint."""
    A = np.ones((1, n_buckets))
    return LinearConstraint(A, lb=Q, ub=Q)


def is_feasible(Q: float, V: np.ndarray, max_participation: float) -> bool:
    """Whether the order can be completed within the participation caps."""
    return float(np.sum(participation_caps(V, max_participation))) >= Q - 1e-6
