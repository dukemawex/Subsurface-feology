"""Validated evaluation metrics for geosteering classification and intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def _pair(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.ndim != 1 or true.shape != pred.shape or true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1-D arrays of equal shape")
    if pd.isna(true).any() or pd.isna(pred).any():
        raise ValueError("Labels must not contain missing values")
    return true, pred


def in_zone_percentage(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    in_zone_label: object = None,
) -> float:
    """Fraction of true in-zone samples predicted as the in-zone label."""
    true, pred = _pair(y_true, y_pred)
    if in_zone_label is None:
        values, counts = np.unique(true, return_counts=True)
        in_zone_label = values[np.argmax(counts)]
    mask = true == in_zone_label
    if not mask.any():
        raise ValueError("in_zone_label is absent from y_true")
    return float((pred[mask] == in_zone_label).mean())


def lag_adjusted_f1(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    boundary_window: int = 5,
    boundary_weight: float = 0.5,
    average: str = "macro",
) -> float:
    """Macro F1 with explicitly weighted samples around true transitions."""
    true, pred = _pair(y_true, y_pred)
    if (
        isinstance(boundary_window, bool)
        or not isinstance(boundary_window, int)
        or boundary_window < 0
    ):
        raise ValueError("boundary_window must be a non-negative integer")
    if not np.isfinite(boundary_weight) or not 0 <= boundary_weight <= 1:
        raise ValueError("boundary_weight must be between 0 and 1")

    transitions = np.where(true[:-1] != true[1:])[0] + 1
    weights = np.ones(len(true))
    for transition in transitions:
        low = max(0, transition - boundary_window)
        high = min(len(true), transition + boundary_window + 1)
        weights[low:high] = boundary_weight
    return float(
        f1_score(true, pred, average=average, sample_weight=weights, zero_division=0)
    )


def aggregate_well_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    groups: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Aggregate within-well metrics without creating fake cross-well boundaries."""
    true, pred = _pair(y_true, y_pred)
    well_groups = np.asarray(groups)
    if well_groups.ndim != 1 or well_groups.shape != true.shape:
        raise ValueError("groups must be a 1-D array aligned with y_true")
    if pd.isna(well_groups).any():
        raise ValueError("groups must not contain missing values")

    weighted_f1 = 0.0
    weighted_in_zone = 0.0
    for well_id in np.unique(well_groups):
        mask = well_groups == well_id
        count = int(mask.sum())
        weighted_f1 += count * lag_adjusted_f1(true[mask], pred[mask])
        weighted_in_zone += count * in_zone_percentage(true[mask], pred[mask])
    return {
        "lag_adjusted_f1": weighted_f1 / len(true),
        "in_zone_percentage": weighted_in_zone / len(true),
    }


def picp(
    y_true: np.ndarray | pd.Series,
    y_lower: np.ndarray | pd.Series,
    y_upper: np.ndarray | pd.Series,
) -> float:
    """Fraction of finite true values inside valid prediction intervals."""
    true = np.asarray(y_true, dtype=float)
    lower = np.asarray(y_lower, dtype=float)
    upper = np.asarray(y_upper, dtype=float)
    if (
        true.ndim != 1
        or true.shape != lower.shape
        or true.shape != upper.shape
        or true.size == 0
    ):
        raise ValueError("Interval arrays must be non-empty 1-D arrays of equal shape")
    if not all(np.isfinite(array).all() for array in (true, lower, upper)):
        raise ValueError("Interval arrays must contain only finite values")
    if (lower > upper).any():
        raise ValueError("Each lower bound must be <= its upper bound")
    covered = (true >= lower) & (true <= upper)
    return float(covered.mean())
