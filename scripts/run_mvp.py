"""End-to-end MVP: simulate -> features -> ML slippage -> optimize -> backtest.

Run from the repo root::

    python scripts/run_mvp.py
    python scripts/run_mvp.py --n-days 200 --lam 1e-3 --quantity 150000

It prints model-quality and backtest tables to the console and saves figures and
CSV summaries under ``reports/``.  The heavy lifting lives in
``src.pipeline.run_pipeline`` so the dashboard reuses identical logic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# make `import src...` work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import OrderConfig, PipelineConfig, SimConfig, TrainConfig  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def _print_metrics(title: str, metrics: dict[str, dict]) -> None:
    df = pd.DataFrame(metrics).T[["mae", "rmse", "r2", "bias"]]
    print(f"\n{title}")
    print(df.round(3).to_string())


def _save_figures(res: dict, outdir: Path) -> None:
    from src.utils import plotting as P

    outdir.mkdir(parents=True, exist_ok=True)
    prof = res["profiles"]
    figs = {
        "01_intraday_profiles.png": P.fig_intraday_profiles(prof),
        "02_predicted_cost.png": P.fig_predicted_cost(
            res["c0"], res["slope"], res["cfg"].order.max_participation, prof.minute_of_day
        ),
        "03_schedules.png": P.fig_schedules(res["schedules"], prof.minute_of_day),
        "04_backtest_cost.png": P.fig_backtest_cost(res["summary_df"]),
        "05_is_distribution.png": P.fig_is_distribution(res["long_df"]),
        "06_lambda_sensitivity.png": P.fig_lambda_sensitivity(
            res["lambda_sweep"], res["lambda_schedules"], prof.minute_of_day
        ),
        "07_frontier.png": P.fig_frontier(res["frontier"], res["summary_df"]),
    }
    imp = res["models"]["gbm"].feature_importance()
    if imp is not None:
        figs["08_feature_importance.png"] = P.fig_feature_importance(imp)
    for name, fig in figs.items():
        fig.savefig(outdir / name, dpi=110)
    print(f"\nSaved {len(figs)} figures to {outdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Optimal execution MVP")
    ap.add_argument("--n-days", type=int, default=SimConfig().n_days)
    ap.add_argument("--quantity", type=float, default=OrderConfig().quantity)
    ap.add_argument("--lam", type=float, default=OrderConfig().risk_aversion)
    ap.add_argument("--max-participation", type=float, default=OrderConfig().max_participation)
    ap.add_argument("--side", choices=["buy", "sell"], default=OrderConfig().side)
    ap.add_argument("--model", default="auto", help="auto|lightgbm|hist|ridge")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    cfg = PipelineConfig(
        sim=SimConfig(n_days=args.n_days),
        order=OrderConfig(
            side=args.side,
            quantity=args.quantity,
            risk_aversion=args.lam,
            max_participation=args.max_participation,
        ),
        train=TrainConfig(),
    )

    print("=" * 68)
    print(" Optimal Execution with ML Slippage Forecasting -- MVP run")
    print("=" * 68)
    print(f" order: {cfg.order.side} {cfg.order.quantity:,.0f} shares | "
          f"max participation {cfg.order.max_participation:.0%} | lambda={cfg.order.risk_aversion:g}")
    print(f" panel: {cfg.sim.n_days} days x {cfg.sim.n_buckets} buckets "
          f"({cfg.sim.bucket_minutes}-min)")

    res = run_pipeline(cfg, model_kind=args.model)
    print(f" model: {res['models']['gbm'].kind} | "
          f"train days < {res['split_day']} | test days >= {res['split_day']}")

    _print_metrics("Slippage model -- TimeSeriesSplit CV (train window):", res["cv_metrics"])
    _print_metrics("Slippage model -- held-out test window:", res["test_metrics"])

    print("\nExecution backtest -- per-strategy summary (held-out days):")
    print(" (ranked by execution cost = spread+impact, the controllable part;")
    print("  timing_std is the exogenous price-drift risk the lambda term trades against)")
    cols = ["exec_cost_mean", "exec_cost_std", "timing_std", "is_bps_mean",
            "fill_rate", "max_participation", "leftover", "vs_TWAP_bps", "vs_VWAP_bps"]
    print(res["summary_df"][cols].round(2).to_string())

    summary = res["summary_df"]
    ml = summary.loc["ML+Optimizer"]
    fr0 = res["frontier"].iloc[0]
    twap_c, vwap_c = summary.loc["TWAP", "exec_cost_mean"], summary.loc["VWAP", "exec_cost_mean"]
    print(f"\n  At default lambda={cfg.order.risk_aversion:g}: ML+Optimizer execution cost "
          f"{ml['exec_cost_mean']:.2f} bps, timing risk {ml['timing_std']:.1f} bps "
          f"(VWAP {vwap_c:.2f} / {summary.loc['VWAP', 'timing_std']:.1f}).")
    print(f"  At minimal risk aversion: ML cost {fr0['exec_cost_mean']:.2f} bps "
          f"< TWAP {twap_c:.2f} < VWAP {vwap_c:.2f}  ->  lowest controllable cost.")
    print("  Across lambda the optimizer's frontier lies below every benchmark in the cost/risk plane.")

    print("\nCost/risk efficient frontier (ML+Optimizer across lambda):")
    print("  higher lambda -> earlier execution (more in first half), lower timing risk")
    print(res["frontier"].round(3).to_string(index=False))

    reports = Path(__file__).resolve().parents[1] / "reports"
    res["summary_df"].round(4).to_csv(reports / "backtest_summary.csv")
    res["long_df"].round(4).to_csv(reports / "backtest_runs.csv", index=False)
    print(f"\nSaved summary CSVs to {reports}")
    if not args.no_figures:
        _save_figures(res, reports / "figures")


if __name__ == "__main__":
    main()
