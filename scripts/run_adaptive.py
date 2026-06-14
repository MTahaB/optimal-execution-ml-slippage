"""Static vs adaptive (closed-loop) execution -- when does adapting pay?

Compares the open-loop ML schedule (decided at the open) against a receding-
horizon policy that re-optimizes every bucket from realized state, across order
sizes. All strategies see the same realized days, so the per-day static-vs-
adaptive difference cancels the common price drift. The result is negative here:
adaptive does not beat the static schedule, because the only surprise in this
market (a near-uniform daily volume scale plus noise) is schedule-invariant and
the price is a random walk -- no intraday structure for re-planning to exploit.

    python scripts/run_adaptive.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.adaptive import receding_horizon_policy, simulate_adaptive  # noqa: E402
from src.backtest.simulator import simulate_execution  # noqa: E402
from src.config import OrderConfig, PipelineConfig, SimConfig, TrainConfig  # noqa: E402
from src.optimization.execution_optimizer import schedule_from_model  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def _static_vs_adaptive(model, profiles, test_bars, c0, slope, sigma_bps, order, sim_cfg):
    """Static ML schedule vs naive and completion-aware adaptive policies."""
    consensus = schedule_from_model(model, profiles, order).schedule
    naive = receding_horizon_policy(c0, slope, profiles.volume, sigma_bps, order)
    aware = receding_horizon_policy(c0, slope, profiles.volume, sigma_bps, order,
                                    pace_floor=consensus)
    s_c, n_c, a_c, s_lo, a_lo = [], [], [], [], []
    for _, db in test_bars.groupby("day"):
        rs = simulate_execution(db, consensus, order, sim_cfg)
        rn = simulate_adaptive(db, naive, order, sim_cfg)
        ra = simulate_adaptive(db, aware, order, sim_cfg)
        s_c.append(rs.execution_cost_bps)
        n_c.append(rn.execution_cost_bps)
        a_c.append(ra.execution_cost_bps)
        s_lo.append(rs.leftover)
        a_lo.append(ra.leftover)
    return {
        "static_cost": float(np.mean(s_c)),
        "naive_cost": float(np.mean(n_c)),
        "aware_cost": float(np.mean(a_c)),
        "naive_improvement": float(np.mean(s_c) - np.mean(n_c)),
        "aware_improvement": float(np.mean(s_c) - np.mean(a_c)),
        "static_leftover": float(np.mean(s_lo)),
        "aware_leftover": float(np.mean(a_lo)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Static vs adaptive execution")
    ap.add_argument("--n-days", type=int, default=120)
    ap.add_argument("--lam", type=float, default=OrderConfig().risk_aversion)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    cfg = PipelineConfig(SimConfig(n_days=args.n_days),
                         OrderConfig(risk_aversion=args.lam), TrainConfig())

    print("=" * 68)
    print(" Static vs Adaptive (closed-loop) execution -- when does it pay?")
    print("=" * 68)

    res = run_pipeline(cfg, model_kind=args.model)
    model, profiles, test_bars = res["models"]["gbm"], res["profiles"], res["test_bars"]
    c0, slope = res["c0"], res["slope"]
    sigma_bps = profiles.sigma * 1e4
    capacity = cfg.order.max_participation * profiles.volume.sum()  # rho * ADV_expected

    # sweep order size as a fraction of executable capacity (how hard caps bind)
    rows = []
    for frac in (0.45, 0.70, 0.90):
        Q = round(frac * capacity, -2)
        order = replace(cfg.order, quantity=float(Q))
        r = _static_vs_adaptive(model, profiles, test_bars, c0, slope, sigma_bps, order, cfg.sim)
        rows.append({"Q_frac_capacity": frac, "quantity": Q, **r})
    df = pd.DataFrame(rows)

    print(f"\nCapacity (rho x expected ADV) = {capacity:,.0f} shares")
    print("\nExecution cost (bps) vs order size -- static vs adaptive policies:")
    print(df[["Q_frac_capacity", "quantity", "static_cost", "naive_cost", "aware_cost",
              "naive_improvement", "aware_improvement", "static_leftover", "aware_leftover"]]
          .round(3).to_string(index=False))

    print("\n  Finding: adaptive execution does NOT beat the static schedule in this market.")
    print("  - naive cost-optimal re-planning underperforms: it defers completion -> more leftover;")
    print("  - completion-aware adaptation (pace floor) closes most of the gap but ties at best;")
    print("  - the static cost-optimal plan + greedy carry is near-optimal here because the volume")
    print("    surprise is an ~uniform daily scale + noise -- no intraday structure for re-planning")
    print("    to exploit. Closed-loop control pays only under structured, detectable deviations.")

    reports = Path(__file__).resolve().parents[1] / "reports"
    df.round(4).to_csv(reports / "adaptive_sweep.csv", index=False)
    print(f"\nSaved adaptive_sweep.csv to {reports}")

    if not args.no_figures:
        from src.utils import plotting as P
        P.fig_adaptive_sweep(df).savefig(reports / "figures" / "12_adaptive_vs_static.png", dpi=110)
        print(f"Saved 12_adaptive_vs_static.png to {reports / 'figures'}")


if __name__ == "__main__":
    main()
