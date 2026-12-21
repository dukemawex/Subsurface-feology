"""Tests for src/data/preprocessor.py."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import (
    add_lag_features,
    align_depth,
    apply_scaler,
    fit_scaler,
)


def _make_well(n=50, well_id="WELL_A"):
    depths = np.linspace(1000, 1049, n)
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "WELL_ID": well_id,
            "DEPTH": depths,
            "GR": rng.standard_normal(n) * 20 + 50,
            "RHOB": rng.standard_normal(n) * 0.1 + 2.3,
            "NPHI": rng.random(n) * 0.3,
            "DT": rng.standard_normal(n) * 5 + 80,
            "RDEP": rng.random(n) * 20 + 5,
            "RSHA": rng.random(n) * 10 + 3,
        }
    )


def test_add_lag_features_causal():
    """Lag features must never reference future rows."""
    df = _make_well(20)
    result = add_lag_features(df, ["GR"], lags=[1, 2])
    # lag1 of row i should equal GR of row i-1
    assert result["GR_lag1"].iloc[2] == pytest.approx(result["GR"].iloc[1])
    assert result["GR_lag2"].iloc[3] == pytest.approx(result["GR"].iloc[1])
    # First row(s) should be NaN (no past data)
    assert pd.isna(result["GR_lag1"].iloc[0])


def test_add_lag_features_no_future_leakage():
    """Lag features at index i must not depend on index i or later."""
    df = _make_well(10)
    result = add_lag_features(df, ["GR"], lags=[1])
    for i in range(1, len(result)):
        expected = result["GR"].iloc[i - 1]
        actual = result["GR_lag1"].iloc[i]
        assert actual == pytest.approx(expected), f"Future leakage at row {i}"


def test_fit_scaler_standardizes():
    wells = [_make_well(50, "A"), _make_well(50, "B")]
    curves = ["GR", "RHOB", "NPHI", "DT", "RDEP", "RSHA"]
    scaler = fit_scaler(wells, curves)
    combined = pd.concat([apply_scaler(w, scaler, curves) for w in wells])
    assert abs(combined["GR"].mean()) < 0.5


def test_align_depth_regular_grid():
    df = pd.DataFrame(
        {
            "WELL_ID": "A",
            "DEPTH": [1000.0, 1000.5, 1001.5, 1002.0],
            "GR": [50.0, 55.0, 60.0, 65.0],
            "RHOB": [2.3, 2.3, 2.4, 2.4],
            "NPHI": [0.2, 0.2, 0.3, 0.3],
            "DT": [80.0, 80.0, 85.0, 85.0],
            "RDEP": [10.0, 10.0, 12.0, 12.0],
            "RSHA": [5.0, 5.0, 6.0, 6.0],
        }
    )
    aligned = align_depth(df, step=0.5)
    # Check monotonically increasing depth
    depths = aligned["DEPTH"].values
    assert (np.diff(depths) > 0).all()


def test_align_depth_never_interpolates_from_future():
    df = pd.DataFrame(
        {
            "WELL_ID": ["A"] * 3,
            "DEPTH": [1000.0, 1001.0, 1002.0],
            "GR": [50.0, np.nan, 5000.0],
        }
    )
    aligned = align_depth(df, step=1.0)
    assert aligned["GR"].tolist() == [50.0, 50.0, 5000.0]

    changed_future = df.copy()
    changed_future.loc[2, "GR"] = -5000.0
    changed = align_depth(changed_future, step=1.0)
    assert changed["GR"].iloc[:2].tolist() == aligned["GR"].iloc[:2].tolist()


def test_align_depth_retains_off_grid_past_measurements():
    df = pd.DataFrame(
        {
            "WELL_ID": ["A"] * 3,
            "DEPTH": [0.0, 0.25, 1.0],
            "GR": [10.0, 20.0, 30.0],
        }
    )
    aligned = align_depth(df, step=0.5)
    assert aligned["DEPTH"].tolist() == [0.0, 0.5, 1.0]
    assert aligned["GR"].tolist() == [10.0, 20.0, 30.0]


def test_align_depth_rejects_duplicate_depths_and_invalid_step():
    df = pd.DataFrame({"WELL_ID": ["A", "A"], "DEPTH": [1.0, 1.0], "GR": [1, 2]})
    with pytest.raises(ValueError, match="unique"):
        align_depth(df)
    with pytest.raises(ValueError, match="positive"):
        align_depth(df.iloc[:1], step=0)


def test_lag_and_window_inputs_are_validated():
    df = _make_well(5)
    with pytest.raises(ValueError, match="positive integers"):
        add_lag_features(df, ["GR"], lags=[0])


def test_scaler_rejects_missing_or_empty_training_data():
    well = _make_well(5)
    with pytest.raises(ValueError, match="missing curves"):
        fit_scaler([well], ["GR", "MISSING"])
    with pytest.raises(ValueError, match="At least one"):
        fit_scaler([], ["GR"])
    with pytest.raises(ValueError, match="missing curves"):
        apply_scaler(well.drop(columns=["GR"]), fit_scaler([well], ["GR"]), ["GR"])
