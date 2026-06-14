"""Central configuration for the optimal-execution pipeline.

Every tunable lives here so that experiments are reproducible and the
ground-truth market model is shared by *all* parts of the system:
the data simulator, the slippage labels, and the backtest simulator.

Units convention
----------------
* Prices are in dollars.
* Spreads / impact / slippage are expressed in **basis points (bps)**:
  1 bps = 0.01% = 1e-4.
* ``sigma`` is a per-bucket (e.g. per-5-minute) return standard deviation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimConfig:
    """Parameters of the synthetic intraday market.

    The cost model is a discrete Almgren-Chriss form.  Trading a participation
    rate ``p = x / V`` in a bucket costs, per share, in bps::

        cost_bps(p) = half_spread_bps + eta_bps * p          (temporary, paid by us)

    and moves the mid for *later* buckets by ``gamma_bps * p`` (permanent).
    """

    seed: int = 7

    # --- panel size ---
    n_days: int = 120
    session_minutes: int = 390          # 6.5h regular US session
    bucket_minutes: int = 5

    arrival_price: float = 100.0

    # --- volume (U-shaped intraday profile) ---
    daily_volume_mean: float = 2_000_000.0
    daily_volume_cv: float = 0.25       # day-to-day variation of total volume
    volume_u_strength: float = 1.3      # 0 = flat, larger = more pronounced U
    volume_noise_cv: float = 0.18       # per-bucket multiplicative noise

    # --- half-spread (bps), U-shaped: wide at open/close, tight midday ---
    spread_base_bps: float = 1.0
    spread_u_amp_bps: float = 5.0
    spread_noise_bps: float = 0.25

    # --- per-bucket return volatility, U-shaped (high at the open) ---
    vol_base: float = 0.0007
    vol_u_amp: float = 0.0013

    # --- market impact ---
    eta_bps: float = 45.0               # temporary impact at 100% participation
    gamma_bps: float = 12.0             # permanent impact at 100% participation
    # impact slope rises in wide-spread (illiquid) buckets: a spread x participation
    # interaction that a linear model misses but gradient boosting can capture.
    spread_impact_coef: float = 0.6

    # --- label noise (idiosyncratic execution noise, bps) ---
    label_noise_bps: float = 0.8

    @property
    def n_buckets(self) -> int:
        return self.session_minutes // self.bucket_minutes

    @property
    def spread_ref_bps(self) -> float:
        """Typical half-spread (mean of the U-profile, whose average is ~1/3)."""
        return self.spread_base_bps + self.spread_u_amp_bps / 3.0


@dataclass
class OrderConfig:
    """The parent order we want to execute."""

    side: str = "buy"                   # "buy" or "sell"
    quantity: float = 100_000.0         # Q, total shares
    max_participation: float = 0.10     # rho, cap on x_t / V_t per bucket
    risk_aversion: float = 1.0e-3       # lambda, trade-off cost vs price risk
    unfilled_penalty_bps: float = 50.0  # forced-liquidation penalty on leftover

    @property
    def sign(self) -> int:
        return 1 if self.side.lower() == "buy" else -1


@dataclass
class TrainConfig:
    """Slippage-model training / validation."""

    model: str = "auto"                 # "auto" -> lightgbm if installed else sklearn
    n_splits: int = 5                   # TimeSeriesSplit folds
    samples_per_bucket: int = 6         # random participations sampled per bucket-day
    test_fraction: float = 0.33         # last fraction of days held out for backtest
    seed: int = 7


@dataclass
class CrowdConfig:
    """Crowding / reflexivity study (see src/backtest/crowd.py)."""

    crowd_mult: float = 3.0                 # total crowd shares = crowd_mult * Q
    phi_grid: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)  # adoption levels to sweep
    nash_damping: float = 0.5               # fixed-point step (0,1]
    nash_max_iter: int = 80
    nash_tol: float = 1e-4                  # ||Δs||_1 / Q stopping tolerance


@dataclass
class PipelineConfig:
    sim: SimConfig
    order: OrderConfig
    train: TrainConfig

    @classmethod
    def default(cls) -> "PipelineConfig":
        return cls(sim=SimConfig(), order=OrderConfig(), train=TrainConfig())
