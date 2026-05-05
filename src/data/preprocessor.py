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
    """Re-index DataFrame to a regular depth grid via linear interpolation.

    Parameters
    ----------
    df:
        Well DataFrame with DEPTH column.
    step:
        Depth sampling interval in meters (0.1524 m ≈ 0.5 ft).
    """
    if df.empty:
        return df
    d_min = df["DEPTH"].min()
    d_max = df["DEPTH"].max()
    new_depth = np.arange(d_min, d_max + step / 2, step)
    df_interp = df.set_index("DEPTH").reindex(new_depth)
    df_interp.index.name = "DEPTH"
    # Interpolate numeric columns only
    num_cols = df_interp.select_dtypes(include=[np.number]).columns
    df_interp[num_cols] = df_interp[num_cols].interpolate(method="index", limit=3)
    # Forward fill categorical/string columns
    cat_cols = df_interp.select_dtypes(exclude=[np.number]).columns
    df_interp[cat_cols] = df_interp[cat_cols].ffill()
    df_interp = df_interp.reset_index()
    # Restore WELL_ID
    if "WELL_ID" not in df_interp.columns and "WELL_ID" in df.columns:
        df_interp.insert(0, "WELL_ID", df["WELL_ID"].iloc[0])
    return df_interp


def add_lag_features(
    df: pd.DataFrame,
    curves: list[str],
    lags: list[int],
) -> pd.DataFrame:
    """Add causal lag features (past depth samples only).

    Positive lag = n samples shallower (past).
    """
    df = df.copy()
    for curve in curves:
        if curve not in df.columns:
            continue
        for lag in lags:
            col_name = f"{curve}_lag{lag}"
            df[col_name] = df[curve].shift(lag)
    return df


def fit_scaler(
    wells: list[pd.DataFrame],
    curves: list[str],
) -> StandardScaler:
    """Fit a StandardScaler on all training wells."""
    data = pd.concat(
        [w[[c for c in curves if c in w.columns]] for w in wells],
        ignore_index=True,
    )
    scaler = StandardScaler()
    scaler.fit(data.dropna())
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: StandardScaler,
    curves: list[str],
) -> pd.DataFrame:
    """Apply a fitted scaler to the given curves in df."""
    df = df.copy()
    cols_present = [c for c in curves if c in df.columns]
    df[cols_present] = scaler.transform(df[cols_present].fillna(0))
    return df


def preprocess_well(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler],
    curves: list[str],
    lag_depths: list[int],
    align: bool = True,
) -> pd.DataFrame:
    """Full preprocessing pipeline for a single well.

    1. Depth alignment
    2. Scale log curves
    3. Add causal lag features
    """
    if align:
        df = align_depth(df)
    if scaler is not None:
        df = apply_scaler(df, scaler, curves)
    df = add_lag_features(df, curves, lag_depths)
    return df


def preprocess_dataset(
    wells: list[pd.DataFrame],
    curves: list[str],
    lag_depths: list[int],
    scaler: Optional[StandardScaler] = None,
    fit_scaler_flag: bool = True,
) -> tuple[list[pd.DataFrame], StandardScaler]:
    """Preprocess a list of well DataFrames.

    Parameters
    ----------
    wells:
        Raw well DataFrames.
    curves:
        Log curve names to scale.
    lag_depths:
        Lag depths for causal feature engineering.
    scaler:
        Pre-fitted scaler. If None and fit_scaler_flag=True, fit from wells.
    fit_scaler_flag:
        Whether to fit a new scaler on these wells.

    Returns
    -------
    (processed_wells, scaler)
    """
    if scaler is None and fit_scaler_flag:
        scaler = fit_scaler(wells, curves)

    processed = []
    for df in wells:
        try:
            p = preprocess_well(df, scaler, curves, lag_depths)
            processed.append(p)
        except Exception as exc:
            well_id = df["WELL_ID"].iloc[0] if "WELL_ID" in df.columns else "unknown"
            logger.warning("Preprocessing failed for well %s: %s", well_id, exc)
    return processed, scaler
