"""The slippage-forecasting model.

A gradient-boosted regressor maps (market/time features, participation) to the
expected temporary execution cost in bps.  LightGBM is used when available and
falls back to scikit-learn's ``HistGradientBoostingRegressor`` (same algorithm
family, no extra build dependency).  A ridge variant is provided as a linear
benchmark.

The optimizer does not call the tree model inside its objective (trees are not
smooth).  Instead :meth:`SlippageModel.linear_coeffs` linearizes the learned
cost curve per bucket into ``cost_bps(p) ~= c0 + slope * p`` by querying the
model at ``p = 0`` and ``p = p_ref`` -- giving the optimizer a clean convex QP.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.labels import model_feature_columns


def _build_estimator(kind: str, random_state: int):
    """Return (resolved_kind, estimator)."""
    if kind in ("auto", "lightgbm"):
        try:
            from lightgbm import LGBMRegressor

            est = LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            )
            return "lightgbm", est
        except Exception:
            if kind == "lightgbm":
                raise
            kind = "hist"

    if kind == "hist":
        from sklearn.ensemble import HistGradientBoostingRegressor

        est = HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=random_state,
        )
        return "hist", est

    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return "ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    raise ValueError(f"unknown model kind: {kind!r}")


class SlippageModel:
    """Forecasts expected execution cost (bps) from features + participation."""

    def __init__(self, kind: str = "auto", random_state: int = 7):
        self.kind, self.model = _build_estimator(kind, random_state)
        self.feature_names: list[str] = model_feature_columns()

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SlippageModel":
        self.feature_names = list(X.columns)
        self.model.fit(X[self.feature_names], np.asarray(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = self.model.predict(X[self.feature_names])
        return np.clip(pred, 0.0, None)

    def feature_importance(self) -> pd.Series | None:
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return None
        return pd.Series(imp, index=self.feature_names).sort_values(ascending=False)

    def linear_coeffs(
        self, frame: pd.DataFrame, p_ref: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Linearize the learned cost curve per bucket: cost(p) ~= c0 + slope*p.

        ``frame`` has one row per bucket and all feature columns except
        ``participation`` (see ``optimizer_feature_frame``).  Returns
        ``(c0, slope)`` arrays of length ``n_buckets`` in bps.
        """
        f0 = frame.assign(participation=0.0)
        fr = frame.assign(participation=p_ref)
        c0 = self.predict(f0)
        slope = (self.predict(fr) - c0) / max(p_ref, 1e-9)
        return c0, np.maximum(slope, 0.0)
