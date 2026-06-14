"""Streamlit dashboard for the optimal-execution engine.

Run from the repo root::

    streamlit run src/dashboard/app.py

Pick an order in the sidebar; the app simulates the market, trains the slippage
model, optimizes the schedule and backtests it against TWAP / VWAP live.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.adaptive import receding_horizon_policy, simulate_adaptive  # noqa: E402
from src.backtest.crowd import (  # noqa: E402
    best_response,
    decay_sweep,
    make_crowd_flow,
    nash_equilibrium,
    phi_star,
    price_of_crowding,
)
from src.backtest.simulator import simulate_execution  # noqa: E402
from src.config import CrowdConfig, OrderConfig, PipelineConfig, SimConfig, TrainConfig  # noqa: E402
from src.pipeline import LAMBDA_SWEEP, run_pipeline  # noqa: E402
from src.utils import plotting as P  # noqa: E402

st.set_page_config(page_title="Optimal Execution", layout="wide")


@st.cache_data(show_spinner="Simulating market, training model, backtesting...")
def _run(side, quantity, max_participation, risk_aversion, n_days, model_kind):
    cfg = PipelineConfig(
        sim=SimConfig(n_days=n_days),
        order=OrderConfig(
            side=side,
            quantity=quantity,
            max_participation=max_participation,
            risk_aversion=risk_aversion,
        ),
        train=TrainConfig(),
    )
    return run_pipeline(cfg, model_kind=model_kind)


@st.cache_data(show_spinner="Running the crowding study (decay sweep + Nash)...")
def _run_crowd(side, quantity, max_participation, risk_aversion, n_days, model_kind, crowd_mult):
    res = _run(side, quantity, max_participation, risk_aversion, n_days, model_kind)
    order, sim_cfg = res["cfg"].order, res["cfg"].sim
    crowd_cfg = CrowdConfig(crowd_mult=crowd_mult)
    consensus = res["schedules"]["ML+Optimizer"]
    prof = res["profiles"]
    c0, slope, V, w = res["c0"], res["slope"], prof.volume, prof.volume_weights
    sigma_bps = prof.sigma * 1e4
    shares = crowd_mult * order.quantity

    decay_df = decay_sweep(consensus, w, res["test_bars"], order, sim_cfg, crowd_cfg)
    br = {phi: best_response(c0, slope, V, sigma_bps, order,
                             make_crowd_flow(consensus, w, phi, shares)).schedule
          for phi in (0.0, 0.5, 1.0)}
    s_eq, history, n_it = nash_equilibrium(c0, slope, V, sigma_bps, order, crowd_cfg,
                                           init=consensus)
    poc = price_of_crowding(consensus, s_eq, res["test_bars"], order, sim_cfg, crowd_cfg)
    return {
        "decay_df": decay_df, "phi_star": phi_star(decay_df), "br": br,
        "s_eq": s_eq, "history": history, "n_it": n_it, "poc": poc,
        "consensus": consensus, "w": w, "Q": order.quantity,
        "minute_of_day": prof.minute_of_day,
    }


@st.cache_data(show_spinner="Running adaptive (closed-loop) execution...")
def _run_adaptive(side, quantity, max_participation, risk_aversion, n_days, model_kind):
    res = _run(side, quantity, max_participation, risk_aversion, n_days, model_kind)
    order, sim_cfg = res["cfg"].order, res["cfg"].sim
    prof, summary = res["profiles"], res["summary_df"]
    consensus = res["schedules"]["ML+Optimizer"]
    policy = receding_horizon_policy(res["c0"], res["slope"], prof.volume,
                                     prof.sigma * 1e4, order, pace_floor=consensus)
    static_c, adapt_c = [], []
    for _, db in res["test_bars"].groupby("day"):
        static_c.append(simulate_execution(db, consensus, order, sim_cfg).execution_cost_bps)
        adapt_c.append(simulate_adaptive(db, policy, order, sim_cfg).execution_cost_bps)
    improvement = float(np.mean(static_c) - np.mean(adapt_c))
    means = {
        "TWAP": summary.loc["TWAP", "exec_cost_mean"],
        "VWAP": summary.loc["VWAP", "exec_cost_mean"],
        "ML static": float(np.mean(static_c)),
        "ML adaptive": float(np.mean(adapt_c)),
    }
    win_rate = float(np.mean(np.array(static_c) > np.array(adapt_c)))
    return {"means": means, "improvement": improvement, "win_rate": win_rate}


# ----------------------------- sidebar -----------------------------
st.sidebar.header("Parent order")
side = st.sidebar.selectbox("Side", ["buy", "sell"])
quantity = st.sidebar.number_input("Quantity (shares)", 10_000, 1_000_000, 100_000, 10_000)
max_part = st.sidebar.slider("Max participation", 0.02, 0.30, 0.10, 0.01)
lam = st.sidebar.select_slider("Risk aversion λ", options=LAMBDA_SWEEP, value=1e-3)
st.sidebar.header("Setup")
n_days = st.sidebar.slider("Simulated days", 40, 250, 120, 10)
model_kind = st.sidebar.selectbox("Slippage model", ["auto", "hist", "ridge"])
st.sidebar.header("Crowding")
crowd_mult = st.sidebar.slider("Crowd size (× order)", 1.0, 8.0, 3.0, 0.5)

res = _run(side, quantity, max_part, lam, n_days, model_kind)
prof = res["profiles"]
summary = res["summary_df"]
ml = summary.loc["ML+Optimizer"]

# ----------------------------- header ------------------------------
st.title("Optimal Execution with ML Slippage Forecasting")
st.caption(
    f"{side} {quantity:,.0f} shares · max participation {max_part:.0%} · λ={lam:g} · "
    f"{n_days} simulated days · model: {res['models']['gbm'].kind}"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("ML+Optimizer cost", f"{ml['exec_cost_mean']:.2f} bps")
c2.metric("vs TWAP", f"{ml['vs_TWAP_bps']:+.2f} bps")
c3.metric("vs VWAP", f"{ml['vs_VWAP_bps']:+.2f} bps")
c4.metric("Timing risk (σ)", f"{ml['timing_std']:.1f} bps")

# ----------------------------- tabs --------------------------------
tab_sched, tab_cost, tab_bt, tab_crowd, tab_model = st.tabs(
    ["Schedule", "Predicted cost & profiles", "Backtest & frontier",
     "Crowding", "Model quality"]
)

with tab_sched:
    st.subheader("Recommended execution schedule")
    sched = res["schedules"]["ML+Optimizer"]
    table = pd.DataFrame({
        "time": [f"{int(m)//60:02d}:{int(m)%60:02d}" for m in prof.minute_of_day],
        "shares": sched.round(0).astype(int),
        "% of order": (sched / sched.sum() * 100).round(2),
        "cum %": (sched.cumsum() / sched.sum() * 100).round(1),
    })
    left, right = st.columns([1, 2])
    left.dataframe(table, height=420, width="stretch")
    right.pyplot(P.fig_schedules(res["schedules"], prof.minute_of_day))

with tab_cost:
    st.subheader("Intraday liquidity / risk profiles")
    st.pyplot(P.fig_intraday_profiles(prof))
    st.subheader("Model-predicted execution cost by bucket")
    st.pyplot(P.fig_predicted_cost(res["c0"], res["slope"], max_part, prof.minute_of_day))

with tab_bt:
    st.subheader("Per-strategy backtest summary (held-out days)")
    cols = ["exec_cost_mean", "exec_cost_std", "timing_std", "is_bps_mean",
            "fill_rate", "leftover", "vs_TWAP_bps", "vs_VWAP_bps"]
    st.dataframe(summary[cols].round(2), width="stretch")
    a, b = st.columns(2)
    a.pyplot(P.fig_backtest_cost(summary))
    b.pyplot(P.fig_frontier(res["frontier"], summary))
    st.caption(
        "The optimizer line lies below every benchmark point: for any timing-risk "
        "budget it executes at lower cost. λ slides along this frontier."
    )

    st.divider()
    st.subheader("Adaptive (closed-loop) vs static execution")
    adp = _run_adaptive(side, quantity, max_part, lam, n_days, model_kind)
    m1, m2 = st.columns(2)
    m1.metric("Adaptive vs static", f"{adp['improvement']:+.2f} bps")
    m2.metric("Days adaptive wins", f"{adp['win_rate']:.0%}")
    st.pyplot(P.fig_adaptive_comparison(adp["means"], adp["improvement"]))
    st.caption(
        "A completion-aware receding-horizon policy re-optimizes from realized state, "
        "yet does not beat the static schedule here: the static cost-optimal plan plus "
        "greedy completion is near-optimal, and this market's surprises (≈uniform daily "
        "volume scale + noise) offer no intraday structure to exploit. Closed-loop control "
        "pays only under structured, detectable deviations."
    )

with tab_crowd:
    st.subheader("What happens when everyone uses the same ML schedule?")
    st.caption(
        "The edge is reflexive: as a fraction φ of competing flow adopts the smart "
        "schedule, it congests the cheap buckets and the edge over VWAP decays — and "
        "eventually inverts. This feedback is only measurable in simulation."
    )
    cr = _run_crowd(side, quantity, max_part, lam, n_days, model_kind, crowd_mult)
    k1, k2, k3 = st.columns(3)
    ps = cr["phi_star"]
    k1.metric("Edge dies at adoption φ*", f"{ps:.0%}" if ps is not None else ">100%")
    k2.metric("Price of crowding", f"{cr['poc']['price_of_crowding']:.3f}×")
    k3.metric("Nash iterations", f"{cr['n_it']}")
    st.pyplot(P.fig_crowd_decay(cr["decay_df"], ps))
    a, b = st.columns(2)
    a.pyplot(P.fig_crowd_schedules(cr["br"], cr["minute_of_day"]))
    b.pyplot(P.fig_nash_convergence(cr["history"], cr["s_eq"], cr["consensus"],
                                    cr["w"], cr["Q"], cr["minute_of_day"]))
    st.caption(
        f"Naive herding on the isolated optimum costs "
        f"{cr['poc']['naive_herding_cost']:.2f} bps; the Nash equilibrium "
        f"(everyone best-responding) costs {cr['poc']['equilibrium_cost']:.2f} bps — "
        "competition pulls the optimal play back toward VWAP."
    )

with tab_model:
    st.subheader("Slippage model quality")
    st.write("TimeSeriesSplit cross-validation (train window):")
    st.dataframe(pd.DataFrame(res["cv_metrics"]).T.round(3), width="stretch")
    st.write("Held-out test window:")
    st.dataframe(pd.DataFrame(res["test_metrics"]).T.round(3), width="stretch")
    imp = res["models"]["gbm"].feature_importance()
    if imp is not None:
        st.pyplot(P.fig_feature_importance(imp))
