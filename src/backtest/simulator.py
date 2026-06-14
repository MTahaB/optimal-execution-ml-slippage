"""Execution simulator: the common, ground-truth fill engine.

Every strategy is scored by running its share schedule through this simulator on
the *realized* path of a single day, so comparisons are apples-to-apples.

Mechanics per bucket ``t`` (processed in order):

1. the effective mid is the realized mid shifted by our accumulated **permanent
   impact** (buys push it up, sells down);
2. we try to trade ``schedule[t]`` plus any **carry** from buckets where we were
   capped, but never more than ``rho * realized_volume_t``;
3. the fill pays a temporary cost ``temporary_cost_bps(participation, spread)``
   from the ground-truth law, so the execution price is worse than the mid;
4. permanent impact accumulates by ``gamma * participation``.

Any inventory left at the deadline is force-liquidated at the final mid with a
stiff penalty -- which is how naive schedules that over-trade thin buckets get
punished.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import OrderConfig, SimConfig
from src.data.simulate import temporary_cost_bps


@dataclass
class ExecutionResult:
    arrival_price: float
    avg_exec_price: float
    is_bps: float                 # implementation shortfall (cost, positive = bad)
    execution_cost_bps: float     # spread + temporary + permanent impact (controllable)
    timing_bps: float             # exogenous drift of the mid vs arrival (mean ~ 0)
    filled: float
    leftover: float
    n_slices: int
    avg_participation: float
    max_participation: float
    market_vwap: float            # volume-weighted mid of the day
    fills: np.ndarray = field(repr=False)
    inventory: np.ndarray = field(repr=False)
    exec_price: np.ndarray = field(repr=False)
    effective_mid: np.ndarray = field(repr=False)

    @property
    def fill_rate(self) -> float:
        return self.filled / (self.filled + self.leftover)


def simulate_execution(
    day_bars: pd.DataFrame,
    schedule: np.ndarray,
    order: OrderConfig,
    sim_cfg: SimConfig,
    crowd_flow: np.ndarray | None = None,
) -> ExecutionResult:
    """Run ``schedule`` through one realized day and return execution metrics.

    ``crowd_flow`` (shares per bucket from competing look-alike traders) creates
    congestion: the focal trader pays impact on the *total* flow ``fill+crowd``
    while only paying for its own ``fill``. ``crowd_flow=None`` reproduces the
    single-agent simulation exactly.
    """
    day = day_bars.sort_values("bucket")
    mid = day["mid"].to_numpy(dtype=float)
    volume = day["volume"].to_numpy(dtype=float)
    half_spread = day["half_spread_bps"].to_numpy(dtype=float)
    n = len(mid)

    side = order.sign
    Q = order.quantity
    schedule = np.asarray(schedule, dtype=float)
    crowd = np.zeros(n) if crowd_flow is None else np.asarray(crowd_flow, dtype=float)

    arrival = float(mid[0])
    caps = order.max_participation * volume
    adv = float(volume.sum())  # daily volume; permanent impact scales with shares/ADV

    fills = np.zeros(n)
    exec_price = np.zeros(n)
    inventory = np.zeros(n)
    participations = np.zeros(n)

    carry = 0.0
    cum_perm_bps = 0.0
    filled = 0.0
    cash = 0.0          # signed notional traded at execution prices
    cost_comp = 0.0     # sum fill * (exec_price - contemporaneous mid): spread+impact
    timing_comp = 0.0   # sum fill * (mid - arrival): exogenous drift

    for t in range(n):
        eff_mid = mid[t] * (1.0 + side * cum_perm_bps / 1e4)
        want = schedule[t] + carry
        remaining = Q - filled
        fill = min(want, caps[t], remaining)
        fill = max(fill, 0.0)
        carry = max(want - fill, 0.0)

        p = fill / volume[t] if volume[t] > 0 else 0.0
        p_total = (fill + crowd[t]) / volume[t] if volume[t] > 0 else 0.0
        cost_bps = temporary_cost_bps(p_total, half_spread[t], sim_cfg)
        px = eff_mid * (1.0 + side * cost_bps / 1e4)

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
    is_bps = side * (avg_exec_price - arrival) / arrival * 1e4
    denom = filled * arrival if filled > 0 else arrival
    execution_cost_bps = side * cost_comp / denom * 1e4
    timing_bps = side * timing_comp / denom * 1e4
    market_vwap = float(np.sum(mid * volume) / np.sum(volume))
    traded = participations[fills > 0]

    return ExecutionResult(
        arrival_price=arrival,
        avg_exec_price=avg_exec_price,
        is_bps=is_bps,
        execution_cost_bps=execution_cost_bps,
        timing_bps=timing_bps,
        filled=float(filled - max(leftover, 0.0)),
        leftover=float(max(leftover, 0.0)),
        n_slices=int(np.sum(fills > 1e-9)),
        avg_participation=float(traded.mean()) if traded.size else 0.0,
        max_participation=float(participations.max()),
        market_vwap=market_vwap,
        fills=fills,
        inventory=inventory,
        exec_price=exec_price,
        effective_mid=mid * (1.0 + side * np.cumsum(
            np.concatenate([[0.0], sim_cfg.gamma_bps * (fills + crowd)[:-1] / adv])
        ) / 1e4),
    )
