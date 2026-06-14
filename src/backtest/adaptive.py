"""Adaptive (closed-loop) execution.

The static schedule is decided once at the open from *expected* profiles. An
adaptive policy instead re-optimizes at every bucket using what it has actually
observed so far -- realized volume, remaining inventory -- which is exactly where
the intraday-dynamic features finally drive decisions.

``simulate_adaptive`` mirrors the fill mechanics of ``simulate_execution``
(temporary + permanent impact, participation caps, crowd congestion, IS
decomposition) but asks a ``policy`` for the desired shares each bucket instead
of replaying a fixed array. The policy owns inventory, so there is no separate
carry term: a shortfall this bucket simply raises the remaining quantity the
policy re-plans over.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.config import OrderConfig, SimConfig
from src.backtest.simulator import ExecutionResult
from src.data.simulate import temporary_cost_bps
from src.optimization.constraints import participation_caps
from src.optimization.execution_optimizer import optimize_schedule

# policy(t, remaining, realized_volume_prefix, realized_mid_prefix) -> desired shares
Policy = Callable[[int, float, np.ndarray, np.ndarray], float]


def simulate_adaptive(
    day_bars: pd.DataFrame,
    policy: Policy,
    order: OrderConfig,
    sim_cfg: SimConfig,
    crowd_flow: np.ndarray | None = None,
) -> ExecutionResult:
    """Closed-loop execution of ``policy`` on one realized day."""
    day = day_bars.sort_values("bucket")
    mid = day["mid"].to_numpy(dtype=float)
    volume = day["volume"].to_numpy(dtype=float)
    half_spread = day["half_spread_bps"].to_numpy(dtype=float)
    n = len(mid)

    side = order.sign
    Q = order.quantity
    crowd = np.zeros(n) if crowd_flow is None else np.asarray(crowd_flow, dtype=float)
    arrival = float(mid[0])
    caps = order.max_participation * volume
    adv = float(volume.sum())

    fills = np.zeros(n)
    exec_price = np.zeros(n)
    inventory = np.zeros(n)
    participations = np.zeros(n)
    cum_perm_bps = filled = cash = cost_comp = timing_comp = 0.0

    for t in range(n):
        remaining = Q - filled
        desired = max(0.0, float(policy(t, remaining, volume[:t], mid[:t])))
        eff_mid = mid[t] * (1.0 + side * cum_perm_bps / 1e4)
        fill = max(0.0, min(desired, caps[t], remaining))

        p = fill / volume[t] if volume[t] > 0 else 0.0
        p_total = (fill + crowd[t]) / volume[t] if volume[t] > 0 else 0.0
        px = eff_mid * (1.0 + side * temporary_cost_bps(p_total, half_spread[t], sim_cfg) / 1e4)

        fills[t] = fill
        participations[t] = p
        exec_price[t] = px
        cash += fill * px
        cost_comp += fill * (px - mid[t])
        timing_comp += fill * (mid[t] - arrival)
        filled += fill
        inventory[t] = Q - filled
        cum_perm_bps += sim_cfg.gamma_bps * (fill + crowd[t]) / adv

    leftover = Q - filled
    if leftover > 1e-6:
        final_mid = mid[-1] * (1.0 + side * cum_perm_bps / 1e4)
        px = final_mid * (1.0 + side * order.unfilled_penalty_bps / 1e4)
        cash += leftover * px
        cost_comp += leftover * (px - mid[-1])
        timing_comp += leftover * (mid[-1] - arrival)
        filled += leftover

    avg_exec_price = cash / filled if filled > 0 else arrival
    denom = filled * arrival if filled > 0 else arrival
    traded = participations[fills > 0]
    return ExecutionResult(
        arrival_price=arrival,
        avg_exec_price=avg_exec_price,
        is_bps=side * (avg_exec_price - arrival) / arrival * 1e4,
        execution_cost_bps=side * cost_comp / denom * 1e4,
        timing_bps=side * timing_comp / denom * 1e4,
        filled=float(filled - max(leftover, 0.0)),
        leftover=float(max(leftover, 0.0)),
        n_slices=int(np.sum(fills > 1e-9)),
        avg_participation=float(traded.mean()) if traded.size else 0.0,
        max_participation=float(participations.max()),
        market_vwap=float(np.sum(mid * volume) / np.sum(volume)),
        fills=fills,
        inventory=inventory,
        exec_price=exec_price,
        effective_mid=mid * (1.0 + side * np.cumsum(
            np.concatenate([[0.0], sim_cfg.gamma_bps * (fills + crowd)[:-1] / adv])
        ) / 1e4),
    )


def receding_horizon_policy(
    c0: np.ndarray,
    slope: np.ndarray,
    V_exp: np.ndarray,
    sigma_bps: np.ndarray,
    order: OrderConfig,
    vol_clip: tuple[float, float] = (0.5, 2.0),
    replan_every: int = 6,
    pace_floor: np.ndarray | None = None,
) -> Policy:
    """Receding-horizon policy: re-solve the QP over the remaining horizon every
    ``replan_every`` buckets and follow the cached plan in between (real desks
    re-plan periodically, not every print -- and it keeps the loop tractable).

    Expected remaining volume is rescaled by the observed intraday volume
    *surprise* ``realized_cum / expected_cum`` (clipped), so the policy reacts to
    days that are busier or thinner than the historical profile.

    ``pace_floor`` (typically the static consensus schedule) imposes a completion
    discipline: cumulative trading never falls below the floor's cumulative, so
    the policy catches up greedily when capped instead of politely deferring --
    without it, cost-optimal re-planning under-fills and leaves inventory at the
    deadline.
    """
    c0 = np.asarray(c0, float)
    slope = np.asarray(slope, float)
    V_exp = np.asarray(V_exp, float)
    sigma_bps = np.asarray(sigma_bps, float)
    n = len(V_exp)
    Q = order.quantity
    floor_cum = None if pace_floor is None else np.cumsum(np.asarray(pace_floor, float))
    state: dict = {"plan": None, "offset": 0}

    def policy(t: int, remaining: float, vol_prefix: np.ndarray, mid_prefix: np.ndarray) -> float:
        if t == 0:  # new day: the policy is reused across days, so reset its state
            state["plan"], state["offset"] = None, 0
        if remaining <= 1e-9:
            return 0.0
        if t >= n - 1:
            return remaining  # last bucket: try to finish

        idx = t - state["offset"]
        stale = state["plan"] is None or idx >= replan_every or idx >= len(state["plan"])
        if stale:
            exp_cum = float(V_exp[:t].sum())
            f = float(np.clip(vol_prefix.sum() / exp_cum, *vol_clip)) if exp_cum > 0 else 1.0
            V_adj = V_exp.copy()
            V_adj[t:] = V_exp[t:] * f
            caps_rem = participation_caps(V_adj[t:], order.max_participation)
            if caps_rem.sum() < remaining:        # behind schedule -> max out now
                state["plan"] = None
                return float(caps_rem[0])
            res = optimize_schedule(
                c0[t:], slope[t:], V_adj[t:], sigma_bps[t:], remaining,
                order.max_participation, order.risk_aversion,
                maxiter=120, fallback=False,
            )
            state["plan"], state["offset"], idx = res.schedule, t, 0

        desired = float(state["plan"][idx])
        if floor_cum is not None:               # completion discipline
            catch_up = float(floor_cum[t]) - (Q - remaining)
            desired = max(desired, catch_up)
        return desired

    return policy


def static_policy(schedule: np.ndarray) -> Policy:
    """Replay a fixed schedule (for comparison / regression against the open-loop sim)."""
    schedule = np.asarray(schedule, dtype=float)

    def policy(t: int, remaining: float, vol_prefix: np.ndarray, mid_prefix: np.ndarray) -> float:
        return float(schedule[t])

    return policy
