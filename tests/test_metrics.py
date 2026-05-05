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
