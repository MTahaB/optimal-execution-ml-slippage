"""Synthetic but realistic intraday market generator.

This module is the single source of *ground truth* for the whole project.
It produces a panel of intraday bars over many trading days with:

* a U-shaped intraday **volume** profile (heavy at the open/close),
* a U-shaped **half-spread** (wide at the open/close, tight midday),
* a U-shaped per-bucket return **volatility** (high at the open),
* a random-walk **mid price** path per day (no drift),
* a known **market-impact** law used to price our own fills.

Because we control the data-generating process, we can (a) build ground-truth
slippage labels and (b) check that the optimizer genuinely exploits the
liquidity structure rather than overfitting noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SimConfig

MARKET_OPEN_MINUTE = 570  # 09:30 expressed in minutes since midnight


def u_shape(n: int) -> np.ndarray:
    """U-shaped weights on ``n`` buckets, valued ~1 at the edges and ~0 midday.

    Uses ``(2s - 1)**2`` over normalized bucket centers ``s in (0, 1)``.
    """
    s = (np.arange(n) + 0.5) / n
    return (2.0 * s - 1.0) ** 2


def expected_volume_weights(cfg: SimConfig) -> np.ndarray:
    """Normalized expected intraday volume curve (sums to 1)."""
    w = 1.0 + cfg.volume_u_strength * u_shape(cfg.n_buckets)
    return w / w.sum()


def spread_profile(cfg: SimConfig) -> np.ndarray:
    """Deterministic half-spread profile in bps (before per-bucket noise)."""
    return cfg.spread_base_bps + cfg.spread_u_amp_bps * u_shape(cfg.n_buckets)


def sigma_profile(cfg: SimConfig) -> np.ndarray:
    """Per-bucket return-volatility profile (before day-level scaling)."""
    return cfg.vol_base + cfg.vol_u_amp * u_shape(cfg.n_buckets)


def simulate_market(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Simulate a multi-day panel of intraday bars.

    Returns
    -------
    pandas.DataFrame
        One row per (day, bucket) with columns:
        ``day, bucket, minute_of_day, mid, volume, half_spread_bps, sigma_true``.
        ``mid`` is the *pre-trade* mid at the start of the bucket and
        ``arrival`` (the day's first mid) is implicitly ``mid`` at bucket 0.
    """
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)

    n_b = cfg.n_buckets
    vol_w = expected_volume_weights(cfg)
    spr = spread_profile(cfg)
    sig = sigma_profile(cfg)
    minute_of_day = MARKET_OPEN_MINUTE + np.arange(n_b) * cfg.bucket_minutes

    frames = []
    for day in range(cfg.n_days):
        # --- daily total-volume shock (mean 1) ---
        day_factor = float(np.exp(rng.normal(-0.5 * cfg.daily_volume_cv ** 2,
                                             cfg.daily_volume_cv)))
        bucket_noise = np.exp(rng.normal(-0.5 * cfg.volume_noise_cv ** 2,
                                         cfg.volume_noise_cv, size=n_b))
        volume = cfg.daily_volume_mean * day_factor * vol_w * bucket_noise
        volume = np.maximum(volume, 1.0)

        # --- realized half-spread ---
        half_spread = np.maximum(
            0.1, spr + rng.normal(0.0, cfg.spread_noise_bps, size=n_b)
        )

        # --- mid price random walk (pre-trade mid at each bucket start) ---
        returns = rng.normal(0.0, sig, size=n_b)
        log_mid = np.concatenate([[0.0], np.cumsum(returns)[:-1]])
        mid = cfg.arrival_price * np.exp(log_mid)

        frames.append(
            pd.DataFrame(
                {
                    "day": day,
                    "bucket": np.arange(n_b),
                    "minute_of_day": minute_of_day,
                    "mid": mid,
                    "volume": volume,
                    "half_spread_bps": half_spread,
                    "sigma_true": sig,  # latent; used only for diagnostics
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def temporary_cost_bps(
    participation: np.ndarray | float,
    half_spread_bps: np.ndarray | float,
    cfg: SimConfig,
) -> np.ndarray | float:
    """Ground-truth temporary execution cost in bps for a given participation.

    ``cost = half_spread + eta * participation * impact_mult`` where the impact
    slope is amplified in wide-spread (illiquid) buckets::

        impact_mult = 1 + spread_impact_coef * (half_spread / spread_ref - 1)

    This is the cost we *pay* on every share and is what the ML model learns to
    forecast.  It stays linear in participation within a bucket (so the optimizer
    is a clean QP), but the spread x participation interaction rewards a model
    that captures non-additive structure.  The stochastic price drift is
    intentionally excluded: it is unforecastable *risk*, handled by the
    optimizer's variance term, not a predictable cost.
    """
    impact_mult = 1.0 + cfg.spread_impact_coef * (half_spread_bps / cfg.spread_ref_bps - 1.0)
    impact_mult = np.maximum(impact_mult, 0.2)
    return half_spread_bps + cfg.eta_bps * participation * impact_mult


def permanent_impact_bps(shares: float, adv: float, cfg: SimConfig) -> float:
    """Ground-truth permanent mid-price move (bps) after executing ``shares``.

    Linear permanent impact scales with the fraction of average daily volume
    traded (``shares / adv``), so the total push over a parent order is
    ``gamma_bps * Q / adv`` regardless of how it is sliced.
    """
    return cfg.gamma_bps * shares / adv


if __name__ == "__main__":  # pragma: no cover - quick smoke check
    c = SimConfig()
    bars = simulate_market(c)
    print(bars.head())
    print(f"\n{len(bars):,} rows over {c.n_days} days x {c.n_buckets} buckets")
    print("expected volume weights sum:", expected_volume_weights(c).sum())
