"""Primary evaluation metrics for geosteering ML tasks.

Metrics
-------
in_zone_percentage   : Fraction of depth samples predicted as the correct
                       formation (treats the dominant class as "in-zone").
lag_adjusted_f1      : Macro F1 that penalises class-transition prediction
                       lag by down-weighting samples near formation boundaries.
picp                 : Prediction Interval Coverage Probability for regression
                       / look-ahead uncertainty tasks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def in_zone_percentage(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    in_zone_label: object = None,
) -> float:
    """Fraction of depth samples where prediction matches the in-zone label.

    Parameters
    ----------
    y_true:
        Ground-truth formation/lithology labels.
    y_pred:
        Predicted labels.
    in_zone_label:
        The label that counts as "in-zone". If None, the most frequent label
        in y_true is used (dominant formation).

    Returns
    -------
    float in [0, 1].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if in_zone_label is None:
        values, counts = np.unique(y_true, return_counts=True)
        in_zone_label = values[np.argmax(counts)]

    mask = y_true == in_zone_label
    if mask.sum() == 0:
        return 0.0
    return float((y_pred[mask] == in_zone_label).mean())


def lag_adjusted_f1(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    boundary_window: int = 5,
    boundary_weight: float = 0.5,
    average: str = "macro",
) -> float:
    """Macro F1 with down-weighted formation boundary samples.

    Samples within `boundary_window` rows of a class transition are given
    weight `boundary_weight`; all other samples receive weight 1.0.

    Parameters
    ----------
    y_true:
        Ground-truth labels.
    y_pred:
        Predicted labels.
    boundary_window:
        Half-window around transitions (samples on each side).
    boundary_weight:
        Sample weight assigned to boundary samples (< 1.0 to down-weight).
    average:
        Averaging method passed to sklearn f1_score.

    Returns
    -------
    float in [0, 1].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Identify boundary samples (transitions in y_true)
    transitions = np.where(y_true[:-1] != y_true[1:])[0] + 1
    weights = np.ones(len(y_true))
    for t in transitions:
        lo = max(0, t - boundary_window)
        hi = min(len(y_true), t + boundary_window + 1)
        weights[lo:hi] = boundary_weight

    return float(
        f1_score(y_true, y_pred, average=average, sample_weight=weights, zero_division=0)
    )


def picp(
    y_true: np.ndarray | pd.Series,
    y_lower: np.ndarray | pd.Series,
    y_upper: np.ndarray | pd.Series,
) -> float:
    """Prediction Interval Coverage Probability.

    Fraction of true values that fall within [y_lower, y_upper].

    Parameters
    ----------
    y_true:
        Ground-truth regression targets.
    y_lower:
        Lower bound of prediction intervals.
    y_upper:
        Upper bound of prediction intervals.

    Returns
    -------
    float in [0, 1].
    """
    y_true = np.asarray(y_true)
    y_lower = np.asarray(y_lower)
    y_upper = np.asarray(y_upper)
    covered = (y_true >= y_lower) & (y_true <= y_upper)
    return float(covered.mean())
