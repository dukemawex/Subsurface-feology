"""Tests for src/features."""

import numpy as np
import pandas as pd
import pytest

from src.features.cross_channel import add_cross_channel_features
from src.features.spatial import add_spatial_features
from src.features.window_stats import add_window_stats


def _make_df(n=50):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "WELL_ID": "A",
            "DEPTH": np.linspace(1000, 1049, n),
            "GR": rng.standard_normal(n) * 20 + 50,
            "RHOB": rng.standard_normal(n) * 0.1 + 2.3,
            "NPHI": rng.random(n) * 0.3,
            "DT": rng.standard_normal(n) * 5 + 80,
            "RDEP": rng.random(n) * 20 + 5,
            "RSHA": rng.random(n) * 10 + 3,
        }
    )


def test_window_stats_causal():
    """Rolling stats must not use future values."""
    df = _make_df(20)
    result = add_window_stats(df, ["GR"], window_sizes=[3])
    # At index 0 the window mean should be NaN (no past data after shift)
    assert pd.isna(result["GR_win3_mean"].iloc[0])


def test_window_stats_columns_created():
    df = _make_df()
    result = add_window_stats(df, ["GR", "RHOB"], window_sizes=[5, 10])
    for curve in ["GR", "RHOB"]:
        for w in [5, 10]:
            assert f"{curve}_win{w}_mean" in result.columns
            assert f"{curve}_win{w}_std" in result.columns


def test_spatial_features_depth_norm():
    df = _make_df()
    result = add_spatial_features(df)
    assert "DEPTH_NORM" in result.columns
    assert result["DEPTH_NORM"].min() >= 0.0
    assert result["DEPTH_NORM"].max() <= 1.0


def test_cross_channel_features():
    df = _make_df()
    result = add_cross_channel_features(df)
    assert "NPHI_RHOB_RATIO" in result.columns
    assert "GR_RHOB_RATIO" in result.columns
    assert "RDEP_RSHA_RATIO" in result.columns
    # No division by zero / NaN from existing data
    assert not result["NPHI_RHOB_RATIO"].isna().any()


def test_window_sizes_must_be_positive():
    with pytest.raises(ValueError, match="positive integers"):
        add_window_stats(_make_df(5), ["GR"], window_sizes=[0])
