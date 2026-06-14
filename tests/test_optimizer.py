"""Tests for the execution optimizer: constraints, optimality, gradient."""

import numpy as np
import pytest

from src.optimization.constraints import is_feasible, participation_caps
from src.optimization.execution_optimizer import optimize_schedule
from src.optimization.objective import (
    cost_term_bps,
    objective_grad,
    objective_value,
)


def _problem(n=20, seed=0):
    rng = np.random.default_rng(seed)
    c0 = 1.0 + 3.0 * rng.random(n)
    slope = 20.0 + 40.0 * rng.random(n)
    V = 10_000.0 + 30_000.0 * rng.random(n)
    sigma_bps = 10.0 + 10.0 * rng.random(n)
    return c0, slope, V, sigma_bps


def test_schedule_satisfies_constraints():
    c0, slope, V, sigma_bps = _problem()
    Q = 30_000.0
    res = optimize_schedule(c0, slope, V, sigma_bps, Q, max_participation=0.1, lam=1e-3)
    caps = participation_caps(V, 0.1)
    assert res.schedule.sum() == pytest.approx(Q, rel=1e-6)
    assert np.all(res.schedule >= -1e-6)
    assert np.all(res.schedule <= caps + 1e-6)


def test_optimizer_beats_twap_on_modeled_cost_at_zero_lambda():
    c0, slope, V, sigma_bps = _problem(seed=1)
    Q = 60_000.0
    res = optimize_schedule(c0, slope, V, sigma_bps, Q, max_participation=0.2, lam=0.0)
    twap = np.full(len(V), Q / len(V))
    opt_cost = cost_term_bps(res.schedule, c0, slope, V, Q)
    twap_cost = cost_term_bps(twap, c0, slope, V, Q)
    assert opt_cost <= twap_cost + 1e-6


def test_higher_lambda_front_loads():
    c0, slope, V, sigma_bps = _problem(seed=2)
    Q = 50_000.0
    lo = optimize_schedule(c0, slope, V, sigma_bps, Q, 0.3, lam=0.0).schedule
    hi = optimize_schedule(c0, slope, V, sigma_bps, Q, 0.3, lam=1e-2).schedule
    half = len(V) // 2
    assert hi[:half].sum() >= lo[:half].sum()


def test_infeasible_order_raises():
    c0, slope, V, sigma_bps = _problem()
    too_big = participation_caps(V, 0.1).sum() * 2
    assert not is_feasible(too_big, V, 0.1)
    with pytest.raises(ValueError):
        optimize_schedule(c0, slope, V, sigma_bps, too_big, 0.1, lam=0.0)


def test_analytic_gradient_matches_finite_difference():
    c0, slope, V, sigma_bps = _problem(seed=3)
    Q = 40_000.0
    rng = np.random.default_rng(7)
    x = rng.random(len(V))
    x = x / x.sum() * Q
    g = objective_grad(x, c0, slope, V, sigma_bps, Q, lam=1e-3)
    eps = 1e-3
    for j in [0, 5, 11, 19]:
        xp, xm = x.copy(), x.copy()
        xp[j] += eps
        xm[j] -= eps
        num = (objective_value(xp, c0, slope, V, sigma_bps, Q, 1e-3)
               - objective_value(xm, c0, slope, V, sigma_bps, Q, 1e-3)) / (2 * eps)
        assert num == pytest.approx(g[j], rel=1e-3, abs=1e-6)
