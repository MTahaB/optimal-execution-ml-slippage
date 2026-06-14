"""Backtest metrics and cross-strategy aggregation.

The primary cost metric is **implementation shortfall** in bps: the average
execution price versus the arrival mid, signed so that positive always means
"worse for us".  Strategies are then compared on mean cost, tail cost, fill
quality, and savings relative to the TWAP / VWAP benchmarks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.simulator import ExecutionResult


def per_run_row(day: int, strategy: str, res: ExecutionResult) -> dict:
    return {
        "day": day,
        "strategy": strategy,
        "is_bps": res.is_bps,
        "execution_cost_bps": res.execution_cost_bps,
        "timing_bps": res.timing_bps,
        "fill_rate": res.fill_rate,
        "leftover": res.leftover,
        "avg_participation": res.avg_participation,
        "max_participation": res.max_participation,
        "n_slices": res.n_slices,
    }


def summarize(long_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run rows into a per-strategy summary table.

    Strategies are ranked by **execution cost** (spread + impact), the part of
    implementation shortfall a scheduler actually controls.  The exogenous
    ``timing`` component is near zero-mean but high variance, so we report its
    dispersion separately as the execution *risk* that the lambda term trades
    against.
    """
    g = long_df.groupby("strategy")
    summary = g.agg(
        exec_cost_mean=("execution_cost_bps", "mean"),
        exec_cost_std=("execution_cost_bps", "std"),
        timing_std=("timing_bps", "std"),
        is_bps_mean=("is_bps", "mean"),
        is_bps_std=("is_bps", "std"),
        fill_rate=("fill_rate", "mean"),
        avg_participation=("avg_participation", "mean"),
        max_participation=("max_participation", "max"),
        leftover=("leftover", "mean"),
        n_slices=("n_slices", "mean"),
    )
    # risk-adjusted cost: controllable cost plus a charge for timing dispersion
    summary["risk_adj_bps"] = summary["exec_cost_mean"] + 0.5 * summary["timing_std"]

    if "TWAP" in summary.index:
        summary["vs_TWAP_bps"] = summary.loc["TWAP", "exec_cost_mean"] - summary["exec_cost_mean"]
    if "VWAP" in summary.index:
        summary["vs_VWAP_bps"] = summary.loc["VWAP", "exec_cost_mean"] - summary["exec_cost_mean"]

    return summary.sort_values("exec_cost_mean")
