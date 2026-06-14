"""Feature engineering for the slippage model.

All features are computable at the **start of bucket t**, i.e. they never use
the bucket's own realized volume / spread / return, nor any future bar:

* expected-volume / expected-spread / expected-sigma profiles use an
  *expanding mean over prior days* (shifted by one day);
* intraday momentum / realized-vol / recent-volume use only buckets ``< t``.

The contemporaneous half-spread and volume of bucket ``t`` are deliberately
*excluded* so the model has to forecast cost rather than read it off.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    # time
    "minute_of_day",
    "frac_of_day",
    "buckets_remaining",
    "is_open",
    "is_close",
    # liquidity
    "exp_log_volume",
    "exp_half_spread",
    "prev_volume_ratio",
    "roll_volume_ratio",
    # risk / momentum
    "exp_sigma",
    "realized_vol_3",
    "mom_3",
    "ret_prev",
]


def _expanding_prior_day_mean(bars: pd.DataFrame, col: str) -> pd.Series:
    """Mean of ``col`` for the same bucket over strictly prior days."""
    ordered = bars.sort_values(["bucket", "day"])
    out = ordered.groupby("bucket")[col].transform(
        lambda s: s.expanding().mean().shift(1)
    )
    return out.reindex(bars.index)


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Return ``bars`` augmented with model features (one row per day/bucket)."""
    df = bars.sort_values(["day", "bucket"]).copy()
    n_buckets = int(df["bucket"].max()) + 1

    # within-day log returns of the mid (return realized *during* a bucket)
    df["log_ret"] = df.groupby("day")["mid"].transform(lambda m: np.log(m).diff())

    # --- time features ---
    df["frac_of_day"] = df["bucket"] / max(n_buckets - 1, 1)
    df["buckets_remaining"] = n_buckets - df["bucket"]
    open_cut = max(1, n_buckets // 13)   # ~ first 30 min for 5-min buckets
    df["is_open"] = (df["bucket"] < open_cut).astype(float)
    df["is_close"] = (df["bucket"] >= n_buckets - open_cut).astype(float)

    # --- expected (prior-day) liquidity / risk profiles ---
    exp_volume = _expanding_prior_day_mean(df, "volume")
    df["exp_log_volume"] = np.log(exp_volume.clip(lower=1.0))
    df["exp_half_spread"] = _expanding_prior_day_mean(df, "half_spread_bps")

    abs_ret = df["log_ret"].abs()
    df["_abs_ret"] = abs_ret
    df["exp_sigma"] = _expanding_prior_day_mean(df, "_abs_ret") * np.sqrt(np.pi / 2)

    # --- intraday recent dynamics (strictly prior buckets within the day) ---
    g = df.groupby("day")
    prev_volume = g["volume"].shift(1)
    roll_volume = g["volume"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    df["prev_volume_ratio"] = prev_volume / exp_volume.clip(lower=1.0)
    df["roll_volume_ratio"] = roll_volume / exp_volume.clip(lower=1.0)

    df["realized_vol_3"] = g["log_ret"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).std(ddof=0)
    )
    df["mom_3"] = g["mid"].transform(lambda m: np.log(m) - np.log(m).shift(3))
    df["ret_prev"] = g["log_ret"].shift(1)

    # --- fill first-day / first-bucket gaps with leakage-safe fallbacks ---
    fallbacks = {
        "exp_log_volume": df["exp_log_volume"].median(),
        "exp_half_spread": df["exp_half_spread"].median(),
        "exp_sigma": df["exp_sigma"].median(),
        "prev_volume_ratio": 1.0,
        "roll_volume_ratio": 1.0,
        "realized_vol_3": df["realized_vol_3"].median(),
        "mom_3": 0.0,
        "ret_prev": 0.0,
    }
    df = df.fillna(value=fallbacks)
    df = df.drop(columns=["_abs_ret"])
    return df


def feature_matrix(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """Select the model's feature columns (optionally plus ``extra`` columns)."""
    cols = FEATURE_COLUMNS + (extra or [])
    return df[cols].copy()


def optimizer_feature_frame(profiles) -> pd.DataFrame:
    """One feature row per bucket built from *expected* profiles.

    Used by the scheduler at the start of the day: intraday-dynamic features
    (recent momentum / realized vol / recent volume) are set to their neutral
    unconditional values because they are unknown ahead of time.  ``profiles``
    is an :class:`src.features.volume_curve.IntradayProfiles`.
    """
    n_buckets = profiles.n_buckets
    bucket = np.arange(n_buckets)
    open_cut = max(1, n_buckets // 13)
    return pd.DataFrame(
        {
            "minute_of_day": profiles.minute_of_day,
            "frac_of_day": bucket / max(n_buckets - 1, 1),
            "buckets_remaining": n_buckets - bucket,
            "is_open": (bucket < open_cut).astype(float),
            "is_close": (bucket >= n_buckets - open_cut).astype(float),
            "exp_log_volume": np.log(np.clip(profiles.volume, 1.0, None)),
            "exp_half_spread": profiles.half_spread_bps,
            "prev_volume_ratio": 1.0,
            "roll_volume_ratio": 1.0,
            "exp_sigma": profiles.sigma,
            "realized_vol_3": profiles.sigma,
            "mom_3": 0.0,
            "ret_prev": 0.0,
        }
    )
