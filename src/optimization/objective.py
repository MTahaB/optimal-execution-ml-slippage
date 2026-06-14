"""Objective for the execution optimizer (convex QP).

Decision variables ``x[t]`` are shares traded in bucket ``t``.  In basis points::

    J(x) = (1/Q) * sum_t  x_t * (c0_t + slope_t * x_t / V_t)        # expected cost
         +  lambda * sum_t (R_t / Q)^2 * sigma_bps_t^2              # price risk

where ``R_t = Q - cumsum(x)_t`` is the inventory still held after bucket ``t``
and ``sigma_bps_t`` is the expected per-bucket return volatility in bps.

* The cost term trades less where the model predicts high cost (wide spread,
  thin volume) and more where it is cheap.
* The risk term penalizes carrying inventory through volatile buckets, which
  pushes execution earlier as ``lambda`` (risk aversion) increases.

Both terms are convex, so the constrained problem has a unique global optimum.
Analytic gradients are provided for the solver.
"""

from __future__ import annotations

import numpy as np


def inventory_after(x: np.ndarray, Q: float) -> np.ndarray:
    """Inventory remaining after trading each bucket: ``R_t = Q - cumsum(x)_t``."""
    return Q - np.cumsum(x)


def cost_term_bps(x: np.ndarray, c0: np.ndarray, slope: np.ndarray, V: np.ndarray, Q: float) -> float:
    participation = x / V
    return float(np.sum(x * (c0 + slope * participation)) / Q)


def risk_term_bps(x: np.ndarray, sigma_bps: np.ndarray, Q: float, lam: float) -> float:
    R = inventory_after(x, Q)
    return float(lam * np.sum((R / Q) ** 2 * sigma_bps ** 2))


def objective_value(
    x: np.ndarray,
    c0: np.ndarray,
    slope: np.ndarray,
    V: np.ndarray,
    sigma_bps: np.ndarray,
    Q: float,
    lam: float,
) -> float:
    return cost_term_bps(x, c0, slope, V, Q) + risk_term_bps(x, sigma_bps, Q, lam)


def objective_grad(
    x: np.ndarray,
    c0: np.ndarray,
    slope: np.ndarray,
    V: np.ndarray,
    sigma_bps: np.ndarray,
    Q: float,
    lam: float,
) -> np.ndarray:
    # d/dx_j of the cost term
    grad_cost = (c0 + 2.0 * (slope / V) * x) / Q

    # d/dx_j of the risk term: -2*lam/Q^2 * sum_{t >= j} R_t * sigma_bps_t^2
    R = inventory_after(x, Q)
    weighted = R * sigma_bps ** 2
    # reverse cumulative sum so position j accumulates all t >= j
    tail = np.cumsum(weighted[::-1])[::-1]
    grad_risk = -2.0 * lam / (Q ** 2) * tail
    return grad_cost + grad_risk
