"""Tests for the crowded-execution study."""

import numpy as np
import pytest

from src.backtest.crowd import (
    best_response,
    decay_sweep,
    focal_cost,
    make_crowd_flow,
    nash_equilibrium,
)
from src.backtest.simulator import simulate_execution
from src.config import CrowdConfig, OrderConfig, SimConfig
from src.data.simulate import simulate_market
from src.features.volume_curve import estimate_profiles
from src.optimization.execution_optimizer import optimize_schedule


def _setup(n_days=8, seed=1):
    bars = simulate_market(SimConfig(n_days=n_days, seed=seed))
    profiles = estimate_profiles(bars)
    V = profiles.volume
    sigma_bps = profiles.sigma * 1e4
    c0 = profiles.half_spread_bps.copy()
    slope = np.full(len(V), 45.0)
    Q = 0.5 * (0.1 * V.sum())  # comfortably feasible under 10% caps
    order = OrderConfig(quantity=Q, max_participation=0.1, risk_aversion=0.0)
    consensus = optimize_schedule(c0, slope, V, sigma_bps, Q, 0.1, 0.0).schedule
    return bars, profiles, c0, slope, V, sigma_bps, order, consensus


def test_crowd_zero_matches_baseline():
    bars, *_ , order, _ = _setup()
    day = bars[bars["day"] == 0]
    sched = np.full(int(day["bucket"].max()) + 1, order.quantity / (int(day["bucket"].max()) + 1))
    r_none = simulate_execution(day, sched, order, SimConfig())
    r_zero = simulate_execution(day, sched, order, SimConfig(), crowd_flow=np.zeros(len(sched)))
    assert r_none.execution_cost_bps == pytest.approx(r_zero.execution_cost_bps, rel=1e-12)
    assert r_none.is_bps == pytest.approx(r_zero.is_bps, rel=1e-12)


def test_cost_increases_with_crowd():
    bars, profiles, c0, slope, V, sigma_bps, order, consensus = _setup()
    w = profiles.volume_weights
    small = make_crowd_flow(consensus, w, 1.0, 1.0 * order.quantity)
    big = make_crowd_flow(consensus, w, 1.0, 5.0 * order.quantity)
    cost_small = focal_cost(bars, consensus, order, SimConfig(), small)
    cost_big = focal_cost(bars, consensus, order, SimConfig(), big)
    assert cost_big > cost_small


def test_best_response_avoids_crowded_buckets():
    bars, profiles, c0, slope, V, sigma_bps, order, consensus = _setup()
    n = len(V)
    half = n // 2
    crowd = np.zeros(n)
    crowd[:half] = 3.0 * order.quantity / half  # dump crowd into the first half
    base = optimize_schedule(c0, slope, V, sigma_bps, order.quantity, 0.1, 0.0).schedule
    br = best_response(c0, slope, V, sigma_bps, order, crowd).schedule
    assert br[:half].sum() < base[:half].sum()


def test_edge_decreasing_in_phi():
    bars, profiles, c0, slope, V, sigma_bps, order, consensus = _setup()
    crowd_cfg = CrowdConfig(crowd_mult=4.0, phi_grid=(0.0, 1.0))
    df = decay_sweep(consensus, profiles.volume_weights, bars, order, SimConfig(), crowd_cfg)
    edge_lo = df.loc[df["phi"] == 0.0, "edge_bps"].iloc[0]
    edge_hi = df.loc[df["phi"] == 1.0, "edge_bps"].iloc[0]
    assert edge_hi < edge_lo  # the ML edge erodes as the crowd piles in


def test_nash_converges_and_flattens():
    bars, profiles, c0, slope, V, sigma_bps, order, consensus = _setup()
    crowd_cfg = CrowdConfig(crowd_mult=4.0, nash_damping=0.5, nash_max_iter=80, nash_tol=1e-4)
    s_eq, history, n_it = nash_equilibrium(c0, slope, V, sigma_bps, order, crowd_cfg,
                                           init=consensus)
    assert s_eq.sum() == pytest.approx(order.quantity, rel=1e-6)
    assert history[-1] < history[0]  # residual shrank (contraction)
    # crowding pulls the equilibrium toward the VWAP allocation: it ends up
    # closer to the volume curve than the isolated (deviating) optimum.
    w = profiles.volume_weights
    d_iso = np.linalg.norm(consensus / consensus.sum() - w)
    d_eq = np.linalg.norm(s_eq / s_eq.sum() - w)
    assert d_eq < d_iso
