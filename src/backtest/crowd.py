"""Crowded execution: the reflexive decay of an ML execution edge.

When many traders run the *same* ML-optimized schedule, their aggregate child
orders congest the very buckets the schedule favours, eroding its advantage.
This module models that feedback on top of the existing single-agent machinery:

* ``make_crowd_flow``  — competing flow as a blend of the smart schedule and VWAP,
* ``best_response``    — the focal trader's optimal reply to a given crowd,
* ``decay_sweep``      — focal cost vs benchmark as adoption ``phi`` rises,
* ``nash_equilibrium`` — the symmetric fixed point of competing executors,
* ``price_of_crowding``— equilibrium cost vs naive "everyone herds" cost.

Only our simulator can measure this cleanly: on historical data a trader's own
order leaves no footprint, so the crowding feedback is unobservable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CrowdConfig, OrderConfig, SimConfig
from src.backtest.simulator import simulate_execution
from src.optimization.execution_optimizer import ScheduleResult, optimize_schedule


def make_crowd_flow(
    consensus: np.ndarray,
    volume_weights: np.ndarray,
    phi: float,
    crowd_shares: float,
) -> np.ndarray:
    """Competing flow (shares per bucket).

    A fraction ``phi`` of the crowd mimics the (normalized) consensus smart
    schedule; the rest trades the VWAP volume curve. ``phi=0`` → VWAP-like crowd
    (spread out); ``phi=1`` → crowd fully concentrated on the smart schedule.
    """
    s = np.asarray(consensus, dtype=float)
    s = s / s.sum()
    w = np.asarray(volume_weights, dtype=float)
    return crowd_shares * (phi * s + (1.0 - phi) * w)


def best_response(
    c0: np.ndarray,
    slope: np.ndarray,
    V: np.ndarray,
    sigma_bps: np.ndarray,
    order: OrderConfig,
    crowd_flow: np.ndarray,
) -> ScheduleResult:
    """Focal trader's cost-minimizing schedule given the crowd's flow."""
    return optimize_schedule(
        c0, slope, V, sigma_bps, order.quantity, order.max_participation,
        order.risk_aversion, crowd_flow=crowd_flow,
    )


def focal_cost(
    test_bars: pd.DataFrame,
    schedule: np.ndarray,
    order: OrderConfig,
    sim_cfg: SimConfig,
    crowd_flow: np.ndarray | None = None,
) -> float:
    """Mean realized execution cost (bps) of ``schedule`` across the test days,
    with ``crowd_flow`` injected as congestion."""
    costs = [
        simulate_execution(db, schedule, order, sim_cfg, crowd_flow=crowd_flow).execution_cost_bps
        for _, db in test_bars.groupby("day")
    ]
    return float(np.mean(costs))


def decay_sweep(
    consensus: np.ndarray,
    volume_weights: np.ndarray,
    test_bars: pd.DataFrame,
    order: OrderConfig,
    sim_cfg: SimConfig,
    crowd_cfg: CrowdConfig,
) -> pd.DataFrame:
    """Focal ML vs VWAP cost as adoption ``phi`` increases.

    Both the ML schedule and the VWAP benchmark are replayed against the *same*
    crowd at each ``phi``; ``edge_bps = vwap_cost - ml_cost`` (positive = ML wins).
    """
    crowd_shares = crowd_cfg.crowd_mult * order.quantity
    vwap_sched = order.quantity * np.asarray(volume_weights, dtype=float)
    rows = []
    for phi in crowd_cfg.phi_grid:
        cf = make_crowd_flow(consensus, volume_weights, phi, crowd_shares)
        ml = focal_cost(test_bars, consensus, order, sim_cfg, cf)
        vw = focal_cost(test_bars, vwap_sched, order, sim_cfg, cf)
        rows.append({"phi": phi, "ml_cost": ml, "vwap_cost": vw, "edge_bps": vw - ml})
    return pd.DataFrame(rows)


def phi_star(decay_df: pd.DataFrame) -> float | None:
    """Adoption level where the ML edge first crosses zero (linear interp), or
    ``None`` if it never does over the swept grid."""
    phi = decay_df["phi"].to_numpy()
    edge = decay_df["edge_bps"].to_numpy()
    for i in range(1, len(phi)):
        if edge[i - 1] > 0 >= edge[i]:
            frac = edge[i - 1] / (edge[i - 1] - edge[i])
            return float(phi[i - 1] + frac * (phi[i] - phi[i - 1]))
    return None


def nash_equilibrium(
    c0: np.ndarray,
    slope: np.ndarray,
    V: np.ndarray,
    sigma_bps: np.ndarray,
    order: OrderConfig,
    crowd_cfg: CrowdConfig,
    init: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float], int]:
    """Symmetric Nash schedule of competing informed executors.

    Damped fixed-point: each trader best-responds to the others (who trade like
    the representative schedule ``s``, scaled to ``crowd_mult * Q`` total shares)
    until the schedule stops moving. Returns ``(schedule, residual_history, iters)``.
    """
    n = len(V)
    Q = order.quantity
    crowd_shares = crowd_cfg.crowd_mult * Q
    s = np.full(n, Q / n) if init is None else np.asarray(init, dtype=float).copy()

    history: list[float] = []
    iters = 0
    for iters in range(1, crowd_cfg.nash_max_iter + 1):
        cf = crowd_shares * (s / s.sum())
        br = best_response(c0, slope, V, sigma_bps, order, cf).schedule
        new = (1.0 - crowd_cfg.nash_damping) * s + crowd_cfg.nash_damping * br
        resid = float(np.abs(new - s).sum() / Q)
        history.append(resid)
        s = new
        if resid < crowd_cfg.nash_tol:
            break
    return s, history, iters


def price_of_crowding(
    consensus: np.ndarray,
    equilibrium: np.ndarray,
    test_bars: pd.DataFrame,
    order: OrderConfig,
    sim_cfg: SimConfig,
    crowd_cfg: CrowdConfig,
) -> dict[str, float]:
    """Compare 'everyone naively herds on the isolated optimum' vs the Nash play.

    Returns the realized focal cost under each, and their ratio (>1 means the
    equilibrium is cheaper than naive herding — the value of not crowding).
    """
    crowd_shares = crowd_cfg.crowd_mult * order.quantity
    naive_crowd = crowd_shares * (np.asarray(consensus) / np.sum(consensus))
    eq_crowd = crowd_shares * (np.asarray(equilibrium) / np.sum(equilibrium))
    naive_cost = focal_cost(test_bars, consensus, order, sim_cfg, naive_crowd)
    eq_cost = focal_cost(test_bars, equilibrium, order, sim_cfg, eq_crowd)
    return {
        "naive_herding_cost": naive_cost,
        "equilibrium_cost": eq_cost,
        "price_of_crowding": naive_cost / eq_cost if eq_cost > 0 else float("nan"),
    }
