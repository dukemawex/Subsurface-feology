"""Tests for src/eval/metrics.py."""

import numpy as np
import pytest

from src.eval.metrics import in_zone_percentage, lag_adjusted_f1, picp


def test_in_zone_percentage_perfect():
    y = np.array(["A", "A", "B", "A"])
    assert in_zone_percentage(y, y) == pytest.approx(1.0)


def test_in_zone_percentage_zero():
    y_true = np.array(["A", "A", "A"])
    y_pred = np.array(["B", "B", "B"])
    assert in_zone_percentage(y_true, y_pred, in_zone_label="A") == pytest.approx(0.0)


def test_in_zone_percentage_explicit_label():
    y_true = np.array(["A", "B", "A", "A"])
    y_pred = np.array(["A", "A", "B", "A"])
    # 2 out of 3 A's predicted correctly
    result = in_zone_percentage(y_true, y_pred, in_zone_label="A")
    assert result == pytest.approx(2 / 3)


def test_lag_adjusted_f1_perfect():
    y = np.array(["A"] * 20 + ["B"] * 20)
    result = lag_adjusted_f1(y, y)
    assert result == pytest.approx(1.0)


def test_lag_adjusted_f1_boundary_downweight():
    """Boundary samples should be down-weighted."""
    y_true = np.array(["A"] * 10 + ["B"] * 10)
    y_pred_good = y_true.copy()
    y_pred_bad = y_true.copy()
    # Make boundary samples wrong
    y_pred_bad[9] = "B"
    y_pred_bad[10] = "A"
    f1_good = lag_adjusted_f1(y_true, y_pred_good)
    f1_bad = lag_adjusted_f1(y_true, y_pred_bad)
    assert f1_good > f1_bad


def test_picp_full_coverage():
    y_true = np.array([1.0, 2.0, 3.0])
    y_lower = np.array([0.0, 1.0, 2.0])
    y_upper = np.array([2.0, 3.0, 4.0])
    assert picp(y_true, y_lower, y_upper) == pytest.approx(1.0)


def test_picp_no_coverage():
    y_true = np.array([5.0, 5.0, 5.0])
    y_lower = np.array([0.0, 0.0, 0.0])
    y_upper = np.array([1.0, 1.0, 1.0])
    assert picp(y_true, y_lower, y_upper) == pytest.approx(0.0)


def test_picp_partial():
    y_true = np.array([1.0, 5.0])
    y_lower = np.array([0.0, 0.0])
    y_upper = np.array([2.0, 2.0])
    assert picp(y_true, y_lower, y_upper) == pytest.approx(0.5)


def test_metric_inputs_must_be_aligned_and_nonempty():
    with pytest.raises(ValueError, match="equal shape"):
        in_zone_percentage(np.array(["A"]), np.array(["A", "B"]))
    with pytest.raises(ValueError, match="non-empty"):
        picp(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError, match="absent"):
        in_zone_percentage(np.array(["A"]), np.array(["A"]), in_zone_label="B")


def test_picp_rejects_nonfinite_and_reversed_intervals():
    with pytest.raises(ValueError, match="finite"):
        picp(np.array([np.nan]), np.array([0.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="lower bound"):
        picp(np.array([1.0]), np.array([2.0]), np.array([0.0]))


def test_lag_adjusted_f1_validates_weighting():
    with pytest.raises(ValueError, match="boundary_window"):
        lag_adjusted_f1(np.array(["A"]), np.array(["A"]), boundary_window=-1)
    with pytest.raises(ValueError, match="boundary_weight"):
        lag_adjusted_f1(np.array(["A"]), np.array(["A"]), boundary_weight=2)


def test_well_aggregation_does_not_create_cross_well_transitions():
    from src.eval.metrics import aggregate_well_metrics

    y_true = np.array(["A"] * 4 + ["B"] * 4)
    y_pred = np.array(["A", "A", "B", "B", "B", "B", "A", "A"])
    groups = np.array(["well-a"] * 4 + ["well-b"] * 4)
    result = aggregate_well_metrics(y_true, y_pred, groups)
    first = aggregate_well_metrics(y_true[:4], y_pred[:4], groups[:4])
    second = aggregate_well_metrics(y_true[4:], y_pred[4:], groups[4:])
    assert result["lag_adjusted_f1"] == pytest.approx(
        (first["lag_adjusted_f1"] + second["lag_adjusted_f1"]) / 2
    )
    assert result["in_zone_percentage"] == pytest.approx(
        (first["in_zone_percentage"] + second["in_zone_percentage"]) / 2
    )
