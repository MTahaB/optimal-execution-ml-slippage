"""Crowded-execution study: does the ML edge survive when everyone adopts it?

Run from the repo root::

    python scripts/run_crowding.py
    python scripts/run_crowding.py --crowd-mult 5 --no-sensitivity

Reuses ``src.pipeline.run_pipeline`` for the trained model / profiles / test days,
then runs the adoption decay sweep, the contrarian best-response, and the Nash
fixed point. Prints phi* and the price of crowding and saves figures + a CSV.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.crowd import (  # noqa: E402
    best_response,
    decay_sweep,
    make_crowd_flow,
    nash_equilibrium,
    phi_star,
    price_of_crowding,
)
from src.config import CrowdConfig, OrderConfig, PipelineConfig, SimConfig, TrainConfig  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def _phi_star_for_eta(eta: float, n_days: int, order: OrderConfig, crowd_cfg: CrowdConfig):
    """Recompute phi* under a different ground-truth impact coefficient eta."""
    cfg = PipelineConfig(SimConfig(n_days=n_days, eta_bps=eta), order, TrainConfig())
    res = run_pipeline(cfg)
    df = decay_sweep(
        res["schedules"]["ML+Optimizer"], res["profiles"].volume_weights,
        res["test_bars"], order, cfg.sim, crowd_cfg,
    )
    return phi_star(df)


def main() -> None:
    ap = argparse.ArgumentParser(description="Crowded execution study")
    ap.add_argument("--n-days", type=int, default=120)
    ap.add_argument("--quantity", type=float, default=OrderConfig().quantity)
    ap.add_argument("--lam", type=float, default=OrderConfig().risk_aversion)
    ap.add_argument("--crowd-mult", type=float, default=CrowdConfig().crowd_mult)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    order = OrderConfig(quantity=args.quantity, risk_aversion=args.lam)
    cfg = PipelineConfig(SimConfig(n_days=args.n_days), order, TrainConfig())
    crowd_cfg = CrowdConfig(crowd_mult=args.crowd_mult)

    print("=" * 68)
    print(" Crowded Execution -- reflexive decay of an ML execution edge")
    print("=" * 68)
    print(f" order: buy {order.quantity:,.0f} | crowd = {crowd_cfg.crowd_mult:g} x Q | "
          f"{args.n_days} days")

    res = run_pipeline(cfg, model_kind=args.model)
    consensus = res["schedules"]["ML+Optimizer"]
    profiles = res["profiles"]
    test_bars = res["test_bars"]
    c0, slope = res["c0"], res["slope"]
    V = profiles.volume
    sigma_bps = profiles.sigma * 1e4
    w = profiles.volume_weights
    crowd_shares = crowd_cfg.crowd_mult * order.quantity

    # --- (A) adoption decay ---
    decay_df = decay_sweep(consensus, w, test_bars, order, cfg.sim, crowd_cfg)
    ps = phi_star(decay_df)
    print("\n(A) Edge vs adoption phi:")
    print(decay_df.round(3).to_string(index=False))
    print(f"  phi* (edge -> 0): {'%.2f' % ps if ps is not None else 'edge stays positive on grid'}")

    # --- (B) contrarian best-response at a few adoption levels ---
    br_schedules = {
        phi: best_response(c0, slope, V, sigma_bps, order,
                           make_crowd_flow(consensus, w, phi, crowd_shares)).schedule
        for phi in (0.0, 0.5, 1.0)
    }
    half = len(V) // 2
    print("\n(B) Best-response first-half share (front-load %) as crowd grows:")
    for phi, s in br_schedules.items():
        print(f"  phi={phi:.1f}: {s[:half].sum() / s.sum() * 100:5.1f}% in first half")

    # --- (C) Nash equilibrium + price of crowding ---
    s_eq, history, n_it = nash_equilibrium(c0, slope, V, sigma_bps, order, crowd_cfg,
                                           init=consensus)
    poc = price_of_crowding(consensus, s_eq, test_bars, order, cfg.sim, crowd_cfg)
    d_iso = float(np.linalg.norm(consensus / consensus.sum() - w))
    d_eq = float(np.linalg.norm(s_eq / s_eq.sum() - w))
    print(f"\n(C) Nash equilibrium: converged in {n_it} iters (residual {history[-1]:.2e})")
    print(f"  distance to VWAP curve: isolated {d_iso:.4f} -> equilibrium {d_eq:.4f} "
          f"(smaller = closer to VWAP)")
    print(f"  naive-herding cost {poc['naive_herding_cost']:.2f} bps vs "
          f"equilibrium {poc['equilibrium_cost']:.2f} bps "
          f"-> price of crowding {poc['price_of_crowding']:.3f}x")

    # --- sensitivity of phi* to the impact coefficient ---
    if not args.no_sensitivity:
        base_eta = cfg.sim.eta_bps
        print("\nSensitivity of phi* to ground-truth impact eta:")
        for mult in (0.6, 1.0, 1.4):
            ps_e = _phi_star_for_eta(base_eta * mult, args.n_days, order, crowd_cfg)
            label = "%.2f" % ps_e if ps_e is not None else ">1 (no crossing)"
            print(f"  eta={base_eta * mult:5.1f} bps -> phi* = {label}")

    reports = Path(__file__).resolve().parents[1] / "reports"
    decay_df.round(4).to_csv(reports / "crowding_summary.csv", index=False)
    print(f"\nSaved crowding_summary.csv to {reports}")

    if not args.no_figures:
        from src.utils import plotting as P

        figdir = reports / "figures"
        P.fig_crowd_decay(decay_df, ps).savefig(figdir / "09_crowd_decay.png", dpi=110)
        P.fig_crowd_schedules(br_schedules, profiles.minute_of_day).savefig(
            figdir / "10_crowd_schedules.png", dpi=110)
        P.fig_nash_convergence(history, s_eq, consensus, w, order.quantity,
                               profiles.minute_of_day).savefig(
            figdir / "11_nash_convergence.png", dpi=110)
        print(f"Saved 3 crowding figures to {figdir}")


if __name__ == "__main__":
    main()
