"""Cross-channel ratio and combination features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_cross_channel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated cross-channel ratio features.

    Ratios added (where curves are available):
    - NPHI_RHOB_RATIO: lithology indicator
    - GR_RHOB_RATIO: shale/sand separator
    - DT_RHOB_RATIO: acoustic impedance proxy
    - RDEP_RSHA_RATIO: invasion/resistivity contrast
    - NEUTDEN_CROSSOVER: NPHI - (2.65 - RHOB) / (2.65 - 1.0) lithology overlay
    """
    df = df.copy()
    eps = 1e-9

    if "NPHI" in df.columns and "RHOB" in df.columns:
        df["NPHI_RHOB_RATIO"] = df["NPHI"] / (df["RHOB"] + eps)

    if "GR" in df.columns and "RHOB" in df.columns:
        df["GR_RHOB_RATIO"] = df["GR"] / (df["RHOB"] + eps)

    if "DT" in df.columns and "RHOB" in df.columns:
        df["DT_RHOB_RATIO"] = df["DT"] / (df["RHOB"] + eps)

    if "RDEP" in df.columns and "RSHA" in df.columns:
        df["RDEP_RSHA_RATIO"] = df["RDEP"] / (df["RSHA"] + eps)

    if "NPHI" in df.columns and "RHOB" in df.columns:
        # Neutron-density crossover: positive = gas/light HC
        df["NEUTDEN_CROSSOVER"] = df["NPHI"] - (2.65 - df["RHOB"]) / (2.65 - 1.0 + eps)

    return df


def build_feature_matrix(
    df: pd.DataFrame,
    curves: list[str],
    window_sizes: list[int],
    lag_depths: list[int],
) -> pd.DataFrame:
    """Build the full feature matrix from a preprocessed well DataFrame.

    Applies window stats, spatial, and cross-channel features.
    """
    from src.features.window_stats import add_window_stats
    from src.features.spatial import add_spatial_features

    df = add_window_stats(df, curves, window_sizes)
    df = add_spatial_features(df)
    df = add_cross_channel_features(df)
    return df
