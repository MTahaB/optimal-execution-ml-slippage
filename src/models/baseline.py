"""Naive baseline slippage model: historical average cost by time bucket.

Predicts the mean realized cost for each intraday time bucket (keyed by
``minute_of_day``), ignoring participation entirely.  It captures the U-shaped
spread profile but is blind to how much *we* trade -- so it should be clearly
beaten by the participation-aware ML model, which is exactly the point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class MeanByBucketBaseline:
    """Predicts cost as the historical mean for the row's ``minute_of_day``."""

    def __init__(self) -> None:
        self.by_bucket: dict[float, float] = {}
        self.global_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MeanByBucketBaseline":
        y = np.asarray(y)
        self.global_mean = float(np.mean(y))
        tmp = pd.DataFrame({"minute_of_day": X["minute_of_day"].to_numpy(), "y": y})
        self.by_bucket = tmp.groupby("minute_of_day")["y"].mean().to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (
            X["minute_of_day"]
            .map(self.by_bucket)
            .fillna(self.global_mean)
            .to_numpy()
        )
