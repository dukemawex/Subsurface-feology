"""Depth-based spatial features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add spatial/depth-based features.

    Features added:
    - DEPTH_NORM: depth normalized within [0, 1] per well
    - DEPTH_DIFF: depth increment between consecutive samples
    - DEPTH_CUMSUM: cumulative depth from well top
    """
    df = df.copy()
    d = df["DEPTH"]
    d_min, d_max = d.min(), d.max()
    df["DEPTH_NORM"] = (d - d_min) / (d_max - d_min + 1e-9)
    df["DEPTH_DIFF"] = d.diff().fillna(0.0)
    df["DEPTH_CUMSUM"] = d - d_min
    return df
