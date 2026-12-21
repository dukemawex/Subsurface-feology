"""Causal rolling window statistics (no future leakage)."""

from __future__ import annotations

import pandas as pd


def add_window_stats(
    df: pd.DataFrame,
    curves: list[str],
    window_sizes: list[int],
) -> pd.DataFrame:
    """Add causal rolling statistics for each curve × window_size combination.

    Uses .shift(1) to ensure strictly causal windows (excludes current row).

    Statistics added: mean, std, min, max, and median.
    """
    if any(
        isinstance(window, bool) or not isinstance(window, int) or window < 1
        for window in window_sizes
    ):
        raise ValueError("window_sizes must contain positive integers")
    df = df.copy()
    for curve in curves:
        if curve not in df.columns:
            continue
        series = df[curve]
        for w in window_sizes:
            shifted = series.shift(1)
            rolled = shifted.rolling(window=w, min_periods=max(1, w // 2))
            df[f"{curve}_win{w}_mean"] = rolled.mean()
            df[f"{curve}_win{w}_std"] = rolled.std()
            df[f"{curve}_win{w}_min"] = rolled.min()
            df[f"{curve}_win{w}_max"] = rolled.max()
            df[f"{curve}_win{w}_median"] = rolled.median()
    return df
