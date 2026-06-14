"""Estimate expected intraday profiles from historical (training) days.

These profiles are the *forecasts* the schedulers consume:

* ``volume_weights[t]``  -> expected fraction of the day's volume in bucket t
                            (drives the VWAP benchmark and the optimizer's
                            participation/impact terms),
* ``volume[t]``          -> expected share volume in bucket t,
* ``half_spread_bps[t]`` -> expected half-spread in bucket t,
* ``sigma[t]``           -> expected per-bucket return volatility.

Everything is estimated by averaging across the supplied days only, so when we
fit on the training window there is no look-ahead into the backtest days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class IntradayProfiles:
    """Bucket-indexed expected liquidity / risk profiles."""

    volume_weights: np.ndarray   # sums to 1
    volume: np.ndarray           # expected shares per bucket
    half_spread_bps: np.ndarray
    sigma: np.ndarray
    minute_of_day: np.ndarray

    @property
    def n_buckets(self) -> int:
        return len(self.volume_weights)


def estimate_profiles(bars: pd.DataFrame) -> IntradayProfiles:
    """Average per-bucket volume, spread and volatility across the given days.

    ``sigma`` is estimated as the cross-day standard deviation of the per-bucket
    log return, which is observable from prices (unlike the latent ``sigma_true``).
    """
    bars = bars.sort_values(["day", "bucket"])
    bars = bars.assign(
        log_ret=bars.groupby("day")["mid"].transform(
            lambda m: np.log(m).diff()
        )
    )

    grp = bars.groupby("bucket")
    volume = grp["volume"].mean().to_numpy()
    half_spread = grp["half_spread_bps"].mean().to_numpy()
    # std of per-bucket return across days; bucket 0 has no return -> backfill.
    sigma = grp["log_ret"].std(ddof=0).to_numpy()
    sigma = pd.Series(sigma).bfill().ffill().to_numpy()
    minute_of_day = grp["minute_of_day"].first().to_numpy()

    weights = volume / volume.sum()
    return IntradayProfiles(
        volume_weights=weights,
        volume=volume,
        half_spread_bps=half_spread,
        sigma=sigma,
        minute_of_day=minute_of_day,
    )
