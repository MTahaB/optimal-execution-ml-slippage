"""Execution strategies: each maps the order + expected profiles to a schedule.

All schedules are decided up front from *expected* (historical) profiles, never
from the realized day, so the backtest is a genuine out-of-sample test.

* **TWAP** -- equal shares per bucket (ignores liquidity).
* **VWAP** -- proportional to the expected volume curve (follows liquidity).
* **Front-loaded** -- linearly decreasing weights (cuts price risk, raises impact).
* **Back-loaded** -- linearly increasing weights (the opposite trade-off).
* **ML + optimizer** -- the convex optimizer fed by the slippage model.
"""

from __future__ import annotations

import numpy as np

from src.config import OrderConfig
from src.features.volume_curve import IntradayProfiles
from src.optimization.execution_optimizer import schedule_from_model


def twap(Q: float, n_buckets: int) -> np.ndarray:
    return np.full(n_buckets, Q / n_buckets)


def vwap(Q: float, profiles: IntradayProfiles) -> np.ndarray:
    return Q * profiles.volume_weights


def front_loaded(Q: float, n_buckets: int, skew: float = 1.0) -> np.ndarray:
    w = np.linspace(1.0 + skew, 1.0 - skew, n_buckets)
    w = np.clip(w, 1e-6, None)
    return Q * w / w.sum()


def back_loaded(Q: float, n_buckets: int, skew: float = 1.0) -> np.ndarray:
    return front_loaded(Q, n_buckets, skew)[::-1].copy()


def build_schedules(model, profiles: IntradayProfiles, order: OrderConfig) -> dict[str, np.ndarray]:
    """Return ``{strategy_name: schedule}`` for every benchmark plus the optimizer."""
    n = profiles.n_buckets
    Q = order.quantity
    opt = schedule_from_model(model, profiles, order)
    return {
        "TWAP": twap(Q, n),
        "VWAP": vwap(Q, profiles),
        "Front-loaded": front_loaded(Q, n),
        "Back-loaded": back_loaded(Q, n),
        "ML+Optimizer": opt.schedule,
    }
