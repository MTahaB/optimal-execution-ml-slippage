"""Time-aware evaluation of the slippage models.

Cross-validation uses :class:`sklearn.model_selection.TimeSeriesSplit` so every
fold trains on the past and tests on the future -- ordinary k-fold would leak
future information into the training set for time-ordered data.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def walk_forward_eval(
    make_model: Callable[[], object],
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
) -> dict[str, float]:
    """Average regression metrics over expanding-window time-series folds."""
    y = np.asarray(y, dtype=float)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for train_idx, test_idx in tscv.split(X):
        model = make_model()
        model.fit(X.iloc[train_idx], y[train_idx])
        pred = model.predict(X.iloc[test_idx])
        rows.append(regression_metrics(y[test_idx], pred))
    agg = pd.DataFrame(rows).mean().to_dict()
    return {k: float(v) for k, v in agg.items()}


def calibration_by_decile(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Mean predicted vs mean realized cost across predicted-value deciles."""
    df = pd.DataFrame({"y": np.asarray(y_true), "pred": np.asarray(y_pred)})
    df["decile"] = pd.qcut(df["pred"].rank(method="first"), 10, labels=False)
    out = df.groupby("decile").agg(
        pred_mean=("pred", "mean"),
        realized_mean=("y", "mean"),
        n=("y", "size"),
    )
    return out.reset_index()
