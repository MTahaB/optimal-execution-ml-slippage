"""Tests for adaptive (closed-loop) execution."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.adaptive import (
    receding_horizon_policy,
    simulate_adaptive,
    static_policy,
)
from src.backtest.simulator import simulate_execution
from src.config import OrderConfig, SimConfig
from src.data.simulate import simulate_market
from src.features.volume_curve import estimate_profiles
from src.optimization.execution_optimizer import optimize_schedule


def _day(mids, volume, half_spread=2.0):
    n = len(mids)
    return pd.DataFrame({
        "bucket": np.arange(n),
        "mid": np.asarray(mids, dtype=float),
        "volume": np.full(n, float(volume)),
        "half_spread_bps": np.full(n, float(half_spread)),
    })


def _coeffs(n_days=8, seed=2):
    bars = simulate_market(SimConfig(n_days=n_days, seed=seed))
    prof = estimate_profiles(bars)
    V = prof.volume
    c0 = prof.half_spread_bps.copy()
    slope = np.full(len(V), 45.0)
    sigma_bps = prof.sigma * 1e4
    return bars, prof, c0, slope, V, sigma_bps


def test_static_policy_matches_open_loop_when_caps_slack():
    # huge volume -> caps never bind -> the closed-loop sim with a fixed policy
    # must reproduce the open-loop simulator exactly.
    n = 10
    bars = _day(np.linspace(100, 101, n), volume=10_000_000.0)
    order = OrderConfig(side="buy", quantity=5000.0, max_participation=0.1)
    sched = np.full(n, order.quantity / n)
    r_open = simulate_execution(bars, sched, order, SimConfig())
    r_loop = simulate_adaptive(bars, static_policy(sched), order, SimConfig())
    assert r_loop.is_bps == pytest.approx(r_open.is_bps, rel=1e-9)
    assert r_loop.execution_cost_bps == pytest.approx(r_open.execution_cost_bps, rel=1e-9)


def test_adaptive_conserves_and_decomposes():
    bars, prof, c0, slope, V, sigma_bps = _coeffs()
    Q = 0.5 * (0.1 * V.sum())
    order = OrderConfig(quantity=Q, max_participation=0.1, risk_aversion=0.0)
    policy = receding_horizon_policy(c0, slope, V, sigma_bps, order)
    day = bars[bars["day"] == 0]
    res = simulate_adaptive(day, policy, order, SimConfig())
    assert res.filled + res.leftover == pytest.approx(Q, rel=1e-6)
    assert res.is_bps == pytest.approx(res.execution_cost_bps + res.timing_bps, rel=1e-6)


def test_adaptive_finishes_when_feasible():
    bars, prof, c0, slope, V, sigma_bps = _coeffs()
    Q = 0.4 * (0.1 * V.sum())   # comfortably inside capacity
    order = OrderConfig(quantity=Q, max_participation=0.1, risk_aversion=0.0)
    policy = receding_horizon_policy(c0, slope, V, sigma_bps, order)
    res = simulate_adaptive(bars[bars["day"] == 0], policy, order, SimConfig())
    assert res.leftover < 1e-6


def test_adaptive_reacts_to_volume_surprise():
    bars, prof, c0, slope, V, sigma_bps = _coeffs()
    Q = 0.4 * (0.1 * V.sum())
    order = OrderConfig(quantity=Q, max_participation=0.1, risk_aversion=0.0)
    policy = receding_horizon_policy(c0, slope, V, sigma_bps, order)

    day = bars[bars["day"] == 0].copy()
    thin = day.copy()
    thin["volume"] = thin["volume"] * 0.5    # half the expected liquidity all day
    f_normal = simulate_adaptive(day, policy, order, SimConfig()).fills
    f_thin = simulate_adaptive(thin, policy, order, SimConfig()).fills
    # the policy should allocate differently once it sees the thinner tape
    diff = np.abs(f_thin / f_thin.sum() - f_normal / f_normal.sum()).sum()
    assert diff > 0.05
