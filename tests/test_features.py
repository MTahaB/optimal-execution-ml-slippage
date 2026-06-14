"""Tests for the market simulator, feature builder and profile estimator."""

import numpy as np
import pytest

from src.config import SimConfig
from src.data.simulate import expected_volume_weights, simulate_market, u_shape
from src.features.build_features import (
    FEATURE_COLUMNS,
    build_features,
    optimizer_feature_frame,
)
from src.features.volume_curve import estimate_profiles


def test_u_shape_is_bounded_and_symmetric():
    u = u_shape(10)
    assert np.all(u >= 0) and np.all(u <= 1)
    assert u == pytest.approx(u[::-1])  # symmetric about midday


def test_expected_volume_weights_sum_to_one():
    w = expected_volume_weights(SimConfig())
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w > 0)


def test_features_have_no_nan_and_expected_columns():
    bars = simulate_market(SimConfig(n_days=8))
    feats = build_features(bars)
    assert len(feats) == len(bars)
    for col in FEATURE_COLUMNS:
        assert col in feats.columns
    assert feats[FEATURE_COLUMNS].isna().to_numpy().sum() == 0


def test_features_do_not_peek_at_contemporaneous_spread():
    # day 0 has no prior history, so its expected spread must be the fallback
    # (the cross-sectional median), never its own realized half-spread.
    cfg = SimConfig(n_days=8)
    bars = simulate_market(cfg)
    feats = build_features(bars)
    day0 = feats[feats["day"] == 0]
    assert not np.allclose(day0["exp_half_spread"], day0["half_spread_bps"])


def test_profiles_shapes_and_weights():
    cfg = SimConfig(n_days=10)
    bars = simulate_market(cfg)
    profiles = estimate_profiles(bars)
    assert profiles.n_buckets == cfg.n_buckets
    assert profiles.volume_weights.sum() == pytest.approx(1.0)
    assert np.all(profiles.sigma >= 0)


def test_optimizer_feature_frame_matches_feature_columns():
    cfg = SimConfig(n_days=6)
    profiles = estimate_profiles(simulate_market(cfg))
    frame = optimizer_feature_frame(profiles)
    assert len(frame) == cfg.n_buckets
    assert set(FEATURE_COLUMNS).issubset(frame.columns)
