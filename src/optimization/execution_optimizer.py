"""Solve for the optimal execution schedule.

Minimizes the convex cost + risk objective subject to completion and
participation constraints (see ``objective.py`` and ``constraints.py``) with
SciPy's SLSQP, falling back to ``trust-constr``.  A small water-filling
projection cleans up any numerical drift so the returned schedule satisfies
``sum(x) == Q`` and ``0 <= x <= rho*V`` exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, minimize

from src.config import OrderConfig
from src.features.build_features import optimizer_feature_frame
from src.features.volume_curve import IntradayProfiles
from src.optimization.constraints import (
    completion_constraint,
    is_feasible,
    participation_caps,
)
from src.optimization.objective import (
    cost_term_bps,
    objective_grad,
    objective_value,
    risk_term_bps,
)


@dataclass
class ScheduleResult:
    schedule: np.ndarray          # shares per bucket
    cost_bps: float               # expected execution cost (model view)
    risk_bps: float               # risk penalty value
    objective: float
    success: bool
    message: str

    @property
    def participation(self) -> np.ndarray:
        return self.schedule


def _project_to_sum(x: np.ndarray, Q: float, caps: np.ndarray, iters: int = 100) -> np.ndarray:
    """Adjust ``x`` to satisfy ``sum(x) == Q`` while honoring ``0 <= x <= caps``."""
    x = np.clip(x, 0.0, caps)
    for _ in range(iters):
        diff = Q - x.sum()
        if abs(diff) < 1e-6:
            break
        room = (caps - x) if diff > 0 else x.copy()
        total = room.sum()
        if total <= 1e-12:
            break
        x = np.clip(x + diff * room / total, 0.0, caps)
    return x


def optimize_schedule(
    c0: np.ndarray,
    slope: np.ndarray,
    V: np.ndarray,
    sigma_bps: np.ndarray,
    Q: float,
    max_participation: float,
    lam: float,
    x0: np.ndarray | None = None,
    maxiter: int = 400,
    crowd_flow: np.ndarray | None = None,
    fallback: bool = True,
) -> ScheduleResult:
    """Solve the QP and return the schedule plus its cost/risk breakdown.

    ``crowd_flow`` (competing shares per bucket) raises the per-bucket cost floor
    by ``slope * crowd_flow / V`` -- a term linear in ``x``, so the problem stays
    convex -- which pushes the focal schedule away from crowded buckets.
    """
    c0, slope, V, sigma_bps = map(np.asarray, (c0, slope, V, sigma_bps))
    if crowd_flow is not None:
        c0 = c0 + slope * np.asarray(crowd_flow, dtype=float) / V
    n = len(V)
    if not is_feasible(Q, V, max_participation):
        raise ValueError(
            f"infeasible: capacity {float(participation_caps(V, max_participation).sum()):,.0f} "
            f"< order {Q:,.0f}; raise max_participation or the horizon."
        )

    caps = participation_caps(V, max_participation)
    if x0 is None:
        w = V / V.sum()
        x0 = _project_to_sum(np.clip(Q * w, 0.0, caps), Q, caps)

    args = (c0, slope, V, sigma_bps, Q, lam)
    bounds = list(zip(np.zeros(n), caps))
    eq = {"type": "eq", "fun": lambda x: float(np.sum(x) - Q), "jac": lambda x: np.ones(n)}

    res = minimize(
        objective_value, x0, args=args, jac=objective_grad, method="SLSQP",
        bounds=bounds, constraints=[eq], options={"maxiter": maxiter, "ftol": 1e-9},
    )
    if not res.success and fallback:
        res = minimize(
            objective_value, x0, args=args, jac=objective_grad, method="trust-constr",
            bounds=Bounds(np.zeros(n), caps),
            constraints=[completion_constraint(n, Q)],
            options={"maxiter": maxiter, "gtol": 1e-9},
        )

    x = _project_to_sum(res.x, Q, caps)
    return ScheduleResult(
        schedule=x,
        cost_bps=cost_term_bps(x, c0, slope, V, Q),
        risk_bps=risk_term_bps(x, sigma_bps, Q, lam),
        objective=objective_value(x, c0, slope, V, sigma_bps, Q, lam),
        success=bool(res.success),
        message=str(res.message),
    )


def schedule_from_model(
    model,
    profiles: IntradayProfiles,
    order: OrderConfig,
) -> ScheduleResult:
    """Build the optimizer inputs from the slippage model + profiles and solve."""
    frame = optimizer_feature_frame(profiles)
    c0, slope = model.linear_coeffs(frame, p_ref=order.max_participation)
    sigma_bps = profiles.sigma * 1.0e4
    return optimize_schedule(
        c0=c0,
        slope=slope,
        V=profiles.volume,
        sigma_bps=sigma_bps,
        Q=order.quantity,
        max_participation=order.max_participation,
        lam=order.risk_aversion,
    )
