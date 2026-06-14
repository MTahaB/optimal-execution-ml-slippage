"""Run every strategy across the held-out days and collect metrics.

Schedules are built once from the *training* profiles (decided up front) and
then replayed on each realized test day through the common simulator.
"""

from __future__ import annotations

import pandas as pd

from src.config import OrderConfig, SimConfig
from src.backtest.metrics import per_run_row, summarize
from src.backtest.simulator import simulate_execution
from src.backtest.strategies import build_schedules
from src.features.volume_curve import IntradayProfiles


def run_backtest(
    model,
    train_profiles: IntradayProfiles,
    test_bars: pd.DataFrame,
    order: OrderConfig,
    sim_cfg: SimConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Backtest all strategies on the test days.

    Returns ``(long_df, summary_df, schedules)`` where ``long_df`` has one row
    per (day, strategy), ``summary_df`` is the per-strategy aggregate and
    ``schedules`` maps strategy -> the (static) share schedule used.
    """
    schedules = build_schedules(model, train_profiles, order)

    rows = []
    for day, day_bars in test_bars.groupby("day"):
        for name, sched in schedules.items():
            res = simulate_execution(day_bars, sched, order, sim_cfg)
            rows.append(per_run_row(int(day), name, res))

    long_df = pd.DataFrame(rows)
    summary_df = summarize(long_df)
    return long_df, summary_df, schedules
