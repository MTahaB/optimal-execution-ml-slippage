"""Matplotlib helpers used by the MVP script and the dashboard.

Every function returns a Figure so callers decide whether to save or display it.
A non-interactive backend is selected so the pipeline runs headless.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.features.volume_curve import IntradayProfiles  # noqa: E402


def _hhmm(minute_of_day: np.ndarray) -> list[str]:
    return [f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in minute_of_day]


def fig_intraday_profiles(profiles: IntradayProfiles) -> plt.Figure:
    x = profiles.minute_of_day
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    axes[0].plot(x, profiles.volume_weights * 100, color="tab:blue")
    axes[0].set_title("Expected volume curve")
    axes[0].set_ylabel("% of daily volume")
    axes[1].plot(x, profiles.half_spread_bps, color="tab:orange")
    axes[1].set_title("Expected half-spread")
    axes[1].set_ylabel("bps")
    axes[2].plot(x, profiles.sigma * 1e4, color="tab:red")
    axes[2].set_title("Expected volatility")
    axes[2].set_ylabel("bps / bucket")
    for ax in axes:
        ax.set_xlabel("time of day (min)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_schedules(schedules: dict[str, np.ndarray], minute_of_day: np.ndarray) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    for name, sched in schedules.items():
        total = sched.sum()
        ax1.plot(minute_of_day, sched, marker=".", ms=3, label=name)
        ax2.plot(minute_of_day, np.cumsum(sched) / total * 100, label=name)
    ax1.set_title("Shares per bucket")
    ax1.set_ylabel("shares")
    ax2.set_title("Cumulative executed")
    ax2.set_ylabel("% of order")
    for ax in (ax1, ax2):
        ax.set_xlabel("time of day (min)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_predicted_cost(
    c0: np.ndarray, slope: np.ndarray, p_ref: float, minute_of_day: np.ndarray
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(minute_of_day, c0, label="floor (spread, p=0)", color="tab:green")
    ax.plot(minute_of_day, c0 + slope * p_ref,
            label=f"at p={p_ref:.0%}", color="tab:purple")
    ax.fill_between(minute_of_day, c0, c0 + slope * p_ref, alpha=0.15, color="tab:purple")
    ax.set_title("Model-predicted execution cost by bucket")
    ax.set_xlabel("time of day (min)")
    ax.set_ylabel("predicted cost (bps)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_backtest_cost(summary_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    order = summary_df.sort_values("exec_cost_mean")
    colors = ["tab:green" if i == "ML+Optimizer" else "tab:gray" for i in order.index]
    ax.bar(order.index, order["exec_cost_mean"], yerr=order["exec_cost_std"],
           capsize=4, color=colors)
    ax.set_title("Mean execution cost by strategy (spread + impact)")
    ax.set_ylabel("bps (lower is better)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def fig_is_distribution(long_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    strategies = list(
        long_df.groupby("strategy")["execution_cost_bps"].mean().sort_values().index
    )
    data = [
        long_df.loc[long_df["strategy"] == s, "execution_cost_bps"].to_numpy()
        for s in strategies
    ]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(strategies) + 1))
    ax.set_xticklabels(strategies, rotation=20)
    ax.set_title("Execution-cost distribution across days")
    ax.set_ylabel("bps")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def fig_lambda_sensitivity(
    lambdas: list[float],
    schedules: list[np.ndarray],
    minute_of_day: np.ndarray,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    for lam, sched in zip(lambdas, schedules):
        ax.plot(minute_of_day, np.cumsum(sched) / sched.sum() * 100,
                label=f"λ={lam:g}")
    ax.set_title("Schedule sensitivity to risk aversion λ")
    ax.set_xlabel("time of day (min)")
    ax.set_ylabel("% of order executed")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_frontier(frontier: pd.DataFrame, summary_df: pd.DataFrame | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(frontier["timing_std"], frontier["exec_cost_mean"], "-o",
            color="tab:purple", label="ML+Optimizer frontier (λ sweep)", zorder=3)
    for _, row in frontier.iterrows():
        ax.annotate(f"λ={row['lambda']:g}",
                    (row["timing_std"], row["exec_cost_mean"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    if summary_df is not None:
        for name in ["TWAP", "VWAP", "Front-loaded", "Back-loaded"]:
            if name in summary_df.index:
                r = summary_df.loc[name]
                ax.scatter(r["timing_std"], r["exec_cost_mean"], s=55, zorder=4)
                ax.annotate(name, (r["timing_std"], r["exec_cost_mean"]),
                            textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("timing risk (std of timing shortfall, bps)")
    ax.set_ylabel("execution cost (bps)")
    ax.set_title("Cost / risk frontier: optimizer vs benchmarks")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def fig_feature_importance(importance: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    imp = importance.sort_values()
    ax.barh(imp.index, imp.to_numpy(), color="tab:blue")
    ax.set_title("Slippage-model feature importance")
    ax.set_xlabel("importance")
    fig.tight_layout()
    return fig


def fig_crowd_decay(decay_df: pd.DataFrame, phi_star: float | None = None) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    ax1.plot(decay_df["phi"], decay_df["ml_cost"], "-o", label="ML+Optimizer", color="tab:green")
    ax1.plot(decay_df["phi"], decay_df["vwap_cost"], "-o", label="VWAP", color="tab:gray")
    ax1.set_title("Focal execution cost vs crowd adoption")
    ax1.set_ylabel("execution cost (bps)")
    ax1.legend(fontsize=8)

    ax2.axhline(0, color="black", lw=0.8)
    ax2.plot(decay_df["phi"], decay_df["edge_bps"], "-o", color="tab:purple")
    ax2.fill_between(decay_df["phi"], decay_df["edge_bps"], 0,
                     where=decay_df["edge_bps"] > 0, alpha=0.15, color="tab:green")
    ax2.fill_between(decay_df["phi"], decay_df["edge_bps"], 0,
                     where=decay_df["edge_bps"] <= 0, alpha=0.15, color="tab:red")
    if phi_star is not None:
        ax2.axvline(phi_star, ls="--", color="tab:red")
        ax2.annotate(f"φ*={phi_star:.2f}", (phi_star, 0), textcoords="offset points",
                     xytext=(6, 10), fontsize=9, color="tab:red")
    ax2.set_title("ML edge over VWAP decays as adoption rises")
    ax2.set_ylabel("edge = VWAP − ML (bps)")
    for ax in (ax1, ax2):
        ax.set_xlabel("crowd adoption φ of the smart schedule")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_crowd_schedules(
    schedules: dict[float, np.ndarray], minute_of_day: np.ndarray
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for phi, sched in schedules.items():
        ax.plot(minute_of_day, sched, marker=".", ms=3, label=f"φ={phi:g}")
    ax.set_title("Best-response schedule morphs to contrarian as φ rises")
    ax.set_xlabel("time of day (min)")
    ax.set_ylabel("shares per bucket")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_nash_convergence(
    history: list[float],
    equilibrium: np.ndarray,
    isolated: np.ndarray,
    vwap_weights: np.ndarray,
    Q: float,
    minute_of_day: np.ndarray,
) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    ax1.semilogy(range(1, len(history) + 1), history, "-o", color="tab:purple")
    ax1.set_title("Nash fixed-point convergence")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("‖Δschedule‖₁ / Q")
    ax1.grid(alpha=0.3, which="both")

    ax2.plot(minute_of_day, isolated, "-o", ms=3, label="isolated optimum", color="tab:green")
    ax2.plot(minute_of_day, equilibrium, "-o", ms=3, label="Nash equilibrium", color="tab:purple")
    ax2.plot(minute_of_day, Q * np.asarray(vwap_weights), "--", label="VWAP", color="tab:gray")
    ax2.set_title("Equilibrium converges toward VWAP")
    ax2.set_xlabel("time of day (min)")
    ax2.set_ylabel("shares per bucket")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_adaptive_sweep(df: pd.DataFrame) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    x = df["Q_frac_capacity"] * 100
    ax1.axhline(0, color="black", lw=0.8)
    ax1.plot(x, df["naive_improvement"], "-o", label="naive adaptive", color="tab:red")
    ax1.plot(x, df["aware_improvement"], "-o", label="completion-aware", color="tab:orange")
    ax1.set_title("Adaptive vs static — neither beats static here")
    ax1.set_ylabel("static − adaptive cost (bps, +ve = adaptive wins)")
    ax1.legend(fontsize=8)

    ax2.plot(x, df["static_leftover"], "-o", label="static (greedy carry)", color="tab:gray")
    ax2.plot(x, df["aware_leftover"], "-o", label="completion-aware adaptive", color="tab:orange")
    ax2.set_title("Why: static's greedy carry leaves least unfilled")
    ax2.set_ylabel("mean leftover (shares)")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.set_xlabel("order size (% of executable capacity)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_adaptive_comparison(means: dict[str, float], improvement_bps: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(means.keys())
    colors = ["tab:green" if k == "ML adaptive" else "tab:gray" for k in names]
    ax.bar(names, [means[k] for k in names], color=colors)
    ax.set_title(f"Static vs adaptive (adaptive saves {improvement_bps:+.2f} bps vs ML static)")
    ax.set_ylabel("execution cost (bps)")
    ax.grid(alpha=0.3, axis="y")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig
