"""Depth alignment, normalization, and causal lag feature engineering."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

LOG_CURVES = ["GR", "RHOB", "NPHI", "DT", "RDEP", "RSHA"]


def align_depth(df: pd.DataFrame, step: float = 0.1524) -> pd.DataFrame:
    """Resample one well onto a regular grid using past observations only.

    Off-grid measurements are retained in a temporary union index. Missing
    values are forward-filled, never linearly interpolated from future depths.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    if "DEPTH" not in df.columns:
        raise ValueError("DEPTH column is required")
    if df.empty:
        return df.copy()
    if "WELL_ID" in df.columns and df["WELL_ID"].nunique(dropna=False) > 1:
        raise ValueError("align_depth accepts exactly one well at a time")

    ordered = df.sort_values("DEPTH").copy()
    depths = pd.to_numeric(ordered["DEPTH"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(depths).all():
        raise ValueError("DEPTH contains NaN or infinite values")
    if len(np.unique(depths)) != len(depths):
        raise ValueError("DEPTH values must be unique within a well")
    ordered["DEPTH"] = depths

    d_min, d_max = float(depths.min()), float(depths.max())
    new_depth = np.arange(d_min, d_max + step / 2, step)
    indexed = ordered.set_index("DEPTH")
    union_index = indexed.index.union(new_depth)
    aligned = indexed.reindex(union_index).sort_index()

    numeric_cols = aligned.select_dtypes(include=[np.number]).columns
    aligned[numeric_cols] = aligned[numeric_cols].ffill(limit=3)
    categorical_cols = aligned.select_dtypes(exclude=[np.number]).columns
    aligned[categorical_cols] = aligned[categorical_cols].ffill()
    aligned = aligned.reindex(new_depth)
    aligned.index.name = "DEPTH"
    return aligned.reset_index()


def add_lag_features(
    df: pd.DataFrame,
    curves: list[str],
    lags: list[int],
) -> pd.DataFrame:
    """Add causal lag features (past depth samples only)."""
    if any(isinstance(lag, bool) or not isinstance(lag, int) or lag < 1 for lag in lags):
        raise ValueError("lags must contain positive integers")
    df = df.copy()
    for curve in curves:
        if curve not in df.columns:
            continue
        for lag in lags:
            df[f"{curve}_lag{lag}"] = df[curve].shift(lag)
    return df


def fit_scaler(wells: list[pd.DataFrame], curves: list[str]) -> StandardScaler:
    """Fit a scaler on explicitly supplied training wells only."""
    if not wells:
        raise ValueError("At least one training well is required")
    if not curves:
        raise ValueError("At least one curve is required")
    frames = []
    for well in wells:
        missing = [curve for curve in curves if curve not in well.columns]
        if missing:
            raise ValueError(f"Training well is missing curves: {missing}")
        frames.append(well[curves])
    data = pd.concat(frames, ignore_index=True).dropna()
    if data.empty:
        raise ValueError("No finite training rows are available for scaling")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scaling data contains infinite values")
    return StandardScaler().fit(data)


def apply_scaler(
    df: pd.DataFrame,
    scaler: StandardScaler,
    curves: list[str],
) -> pd.DataFrame:
    """Apply a fitted scaler without converting missing measurements to zero."""
    df = df.copy()
    missing = [curve for curve in curves if curve not in df.columns]
    if missing:
        raise ValueError(f"Dataframe is missing curves: {missing}")
    if scaler.n_features_in_ != len(curves):
        raise ValueError("Scaler was fitted with a different curve set")
    df[curves] = scaler.transform(df[curves])
    return df


def preprocess_well(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler],
    curves: list[str],
    lag_depths: list[int],
    align: bool = True,
) -> pd.DataFrame:
    """Apply causal alignment, optional scaling, and causal lag features."""
    if align:
        df = align_depth(df)
    if scaler is not None:
        df = apply_scaler(df, scaler, curves)
    return add_lag_features(df, curves, lag_depths)


def preprocess_dataset(
    wells: list[pd.DataFrame],
    curves: list[str],
    lag_depths: list[int],
    scaler: Optional[StandardScaler] = None,
    fit_scaler_flag: bool = True,
) -> tuple[list[pd.DataFrame], Optional[StandardScaler]]:
    """Preprocess wells, fitting only on the caller's explicit training set.

    Cross-validation callers should pass ``fit_scaler_flag=False`` and fit a
    fresh scaler inside each training fold in the model implementation.
    """
    if scaler is None and fit_scaler_flag:
        scaler = fit_scaler(wells, curves)

    processed = []
    for df in wells:
        try:
            processed.append(preprocess_well(df, scaler, curves, lag_depths))
        except Exception as exc:
            well_id = df["WELL_ID"].iloc[0] if "WELL_ID" in df.columns else "unknown"
            logger.warning("Preprocessing failed for well %s: %s", well_id, exc)
    if wells and not processed:
        raise ValueError("Preprocessing failed for every well")
    return processed, scaler
