"""End-to-end pipeline assembled as a single callable.

``run_pipeline`` wires every stage together and returns all artifacts in a dict
so both the CLI (``scripts/run_mvp.py``) and the Streamlit dashboard share the
exact same logic.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src.backtest.benchmark import run_backtest
from src.backtest.simulator import simulate_execution
from src.config import PipelineConfig
from src.data.labels import make_training_table, model_feature_columns
from src.data.simulate import simulate_market
from src.features.build_features import build_features, optimizer_feature_frame
from src.features.volume_curve import estimate_profiles
from src.models.baseline import MeanByBucketBaseline
from src.models.evaluate import regression_metrics, walk_forward_eval
from src.models.slippage_model import SlippageModel
from src.optimization.execution_optimizer import schedule_from_model

LAMBDA_SWEEP = [0.0, 3e-4, 1e-3, 3e-3, 1e-2]


def run_pipeline(cfg: PipelineConfig, model_kind: str = "auto") -> dict:
    """Run the whole pipeline and return all artifacts in a dict."""
    bars = simulate_market(cfg.sim)
    n_test = max(1, round(cfg.train.test_fraction * cfg.sim.n_days))
    split_day = cfg.sim.n_days - n_test

    feats = build_features(bars)
    train_feats = feats[feats["day"] < split_day]
    test_feats = feats[feats["day"] >= split_day]
    test_bars = bars[bars["day"] >= split_day]

    profiles = estimate_profiles(bars[bars["day"] < split_day])

    train_table = make_training_table(train_feats, cfg.sim, cfg.train)
    test_table = make_training_table(test_feats, cfg.sim, cfg.train)

    feat_cols = model_feature_columns()
    Xtr, ytr = train_table[feat_cols], train_table["cost_bps"].to_numpy()
    Xte, yte = test_table[feat_cols], test_table["cost_bps"].to_numpy()

    # --- time-series cross-validation on the training window ---
    cv_metrics = {
        "Baseline (mean/bucket)": walk_forward_eval(
            MeanByBucketBaseline, train_table[["minute_of_day"]], ytr, cfg.train.n_splits
        ),
        "Ridge": walk_forward_eval(
            lambda: SlippageModel("ridge"), Xtr, ytr, cfg.train.n_splits
        ),
        "Gradient boosting": walk_forward_eval(
            lambda: SlippageModel(model_kind), Xtr, ytr, cfg.train.n_splits
        ),
    }

    # --- fit final models and score on the held-out test window ---
    gbm = SlippageModel(model_kind).fit(Xtr, ytr)
    ridge = SlippageModel("ridge").fit(Xtr, ytr)
    base = MeanByBucketBaseline().fit(train_table[["minute_of_day"]], ytr)
    test_metrics = {
        "Baseline (mean/bucket)": regression_metrics(
            yte, base.predict(test_table[["minute_of_day"]])
        ),
        "Ridge": regression_metrics(yte, ridge.predict(Xte)),
        "Gradient boosting": regression_metrics(yte, gbm.predict(Xte)),
    }

    # --- backtest all strategies on the held-out days ---
    long_df, summary_df, schedules = run_backtest(
        gbm, profiles, test_bars, cfg.order, cfg.sim
    )

    # --- artifacts for plots ---
    frame = optimizer_feature_frame(profiles)
    c0, slope = gbm.linear_coeffs(frame, p_ref=cfg.order.max_participation)
    lambda_schedules = [
        schedule_from_model(gbm, profiles, replace(cfg.order, risk_aversion=lam)).schedule
        for lam in LAMBDA_SWEEP
    ]

    # cost/risk efficient frontier: backtest the optimizer at each lambda
    half = profiles.n_buckets // 2
    frontier_rows = []
    for lam, sched in zip(LAMBDA_SWEEP, lambda_schedules):
        costs, timings = [], []
        for _, day_bars in test_bars.groupby("day"):
            r = simulate_execution(day_bars, sched, cfg.order, cfg.sim)
            costs.append(r.execution_cost_bps)
            timings.append(r.timing_bps)
        frontier_rows.append({
            "lambda": lam,
            "exec_cost_mean": float(np.mean(costs)),
            "timing_std": float(np.std(timings)),
            "first_half_pct": float(sched[:half].sum() / sched.sum() * 100),
        })
    frontier = pd.DataFrame(frontier_rows)

    return {
        "cfg": cfg,
        "bars": bars,
        "test_bars": test_bars,
        "profiles": profiles,
        "models": {"gbm": gbm, "ridge": ridge, "baseline": base},
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "long_df": long_df,
        "summary_df": summary_df,
        "schedules": schedules,
        "c0": c0,
        "slope": slope,
        "lambda_sweep": LAMBDA_SWEEP,
        "lambda_schedules": lambda_schedules,
        "frontier": frontier,
        "split_day": split_day,
    }
