"""Tests for the execution simulator: conservation, decomposition, caps."""

import numpy as np
import pandas as pd
import pytest

from src.config import OrderConfig, SimConfig
from src.backtest.simulator import simulate_execution


def _day_bars(mids, volume=1000.0, half_spread=2.0):
    n = len(mids)
    return pd.DataFrame(
        {
            "bucket": np.arange(n),
            "mid": np.asarray(mids, dtype=float),
            "volume": np.full(n, float(volume)),
            "half_spread_bps": np.full(n, float(half_spread)),
        }
    )


def test_shares_are_conserved():
    bars = _day_bars([100.0] * 5, volume=1000.0)
    order = OrderConfig(side="buy", quantity=2000.0, max_participation=0.5)
    res = simulate_execution(bars, np.full(5, 400.0), order, SimConfig())
    assert res.filled + res.leftover == pytest.approx(order.quantity, rel=1e-9)


def test_is_decomposes_into_cost_plus_timing():
    bars = _day_bars([100.0, 100.5, 101.0, 100.8, 101.2], volume=5000.0)
    order = OrderConfig(side="buy", quantity=2000.0, max_participation=0.5)
    res = simulate_execution(bars, np.full(5, 400.0), order, SimConfig())
    assert res.is_bps == pytest.approx(res.execution_cost_bps + res.timing_bps, rel=1e-6)


def test_no_drift_means_zero_timing():
    bars = _day_bars([100.0] * 6, volume=3000.0)
    order = OrderConfig(side="buy", quantity=1200.0, max_participation=0.5)
    res = simulate_execution(bars, np.full(6, 200.0), order, SimConfig())
    assert res.timing_bps == pytest.approx(0.0, abs=1e-9)
    assert res.execution_cost_bps > 0.0  # spread + impact always cost something


def test_participation_capped_and_carry_rolls_over():
    bars = _day_bars([100.0] * 5, volume=1000.0)
    order = OrderConfig(side="buy", quantity=2000.0, max_participation=0.5)
    # ask for everything in bucket 0; caps are 500/bucket -> must roll over
    schedule = np.array([2000.0, 0, 0, 0, 0])
    res = simulate_execution(bars, schedule, order, SimConfig())
    assert res.max_participation <= 0.5 + 1e-9
    assert res.filled + res.leftover == pytest.approx(2000.0, rel=1e-9)
    assert res.n_slices >= 4  # 2000 / (0.5*1000) = 4 full buckets


def test_buy_with_upward_drift_has_positive_timing():
    bars = _day_bars(np.linspace(100.0, 102.0, 6), volume=4000.0)
    order = OrderConfig(side="buy", quantity=1200.0, max_participation=0.5)
    res = simulate_execution(bars, np.full(6, 200.0), order, SimConfig())
    assert res.timing_bps > 0.0
