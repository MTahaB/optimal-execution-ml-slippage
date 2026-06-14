"""Build the supervised training table for the slippage model.

For every (day, bucket) we draw several candidate participation rates and price
each one with the ground-truth temporary-cost law (plus idiosyncratic noise).
The model therefore learns the mapping

    (market/time features, participation)  ->  expected execution cost in bps.

The realized half-spread enters the *label* (ground truth) but is **not** a
feature, so the model must forecast cost from observable history, exactly as it
would have to live.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SimConfig, TrainConfig
from src.data.simulate import temporary_cost_bps
from src.features.build_features import FEATURE_COLUMNS

MAX_LABEL_PARTICIPATION = 0.25  # sample beyond the operating cap to map the curve


def make_training_table(
    feats: pd.DataFrame,
    sim_cfg: SimConfig,
    train_cfg: TrainConfig,
) -> pd.DataFrame:
    """Return a long table of (features, participation, cost_bps) samples."""
    rng = np.random.default_rng(train_cfg.seed)
    k = train_cfg.samples_per_bucket

    base = feats[FEATURE_COLUMNS + ["day", "bucket", "half_spread_bps"]]
    # repeat each bucket row k times
    rep = base.loc[base.index.repeat(k)].reset_index(drop=True)

    n = len(rep)
    # bias sampling toward smaller participations but still cover the tail
    participation = (rng.random(n) ** 1.5) * MAX_LABEL_PARTICIPATION
    rep["participation"] = participation

    clean = temporary_cost_bps(participation, rep["half_spread_bps"].to_numpy(), sim_cfg)
    noise = rng.normal(0.0, sim_cfg.label_noise_bps, size=n)
    rep["cost_bps"] = np.maximum(clean + noise, 0.0)

    return rep.drop(columns=["half_spread_bps"])


def model_feature_columns() -> list[str]:
    """Feature columns the slippage model is trained on (market + participation)."""
    return FEATURE_COLUMNS + ["participation"]
