"""Tests for rolling inference with a deterministic fake classifier."""

from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from src.eval import backtesting
from src.eval.metrics import aggregate_well_metrics


class FakeClassifier:
    def __init__(self):
        self.label_encoder = LabelEncoder().fit(["A", "B"])

    def predict_proba(self, X):
        return np.tile(np.array([[0.8, 0.2]]), (len(X), 1))


def well(well_id, label="A"):
    return pd.DataFrame(
        {
            "WELL_ID": [well_id] * 4,
            "DEPTH": [1000.0, 1001.0, 1002.0, 1003.0],
            "GR": [1.0, 2.0, 3.0, 4.0],
            "LABEL": [label] * 4,
        }
    )


def test_rolling_predict_validates_and_preserves_rows():
    result = backtesting.rolling_predict(FakeClassifier(), well("a"), ["GR"], "LABEL", chunk_size=2)
    assert len(result) == 4
    assert result["y_pred"].tolist() == ["A"] * 4
    assert result["proba_A"].tolist() == pytest.approx([0.8] * 4)
    with pytest.raises(ValueError, match="positive"):
        backtesting.rolling_predict(FakeClassifier(), well("a"), ["GR"], "LABEL", 0)
    with pytest.raises(ValueError, match="missing columns"):
        backtesting.rolling_predict(FakeClassifier(), well("a"), ["MISSING"], "LABEL")


def test_backtest_aggregates_within_wells(monkeypatch):
    monkeypatch.setattr(backtesting.mlflow, "start_run", lambda **kwargs: nullcontext())
    monkeypatch.setattr(backtesting.mlflow, "log_metrics", lambda *args, **kwargs: None)
    wells = [well("a", "A"), well("b", "B")]
    result = backtesting.run_backtest(FakeClassifier(), wells, ["GR"], "LABEL")
    expected = aggregate_well_metrics(
        np.array(["A"] * 4 + ["B"] * 4),
        np.array(["A"] * 8),
        np.array(["a"] * 4 + ["b"] * 4),
    )
    assert result["backtest_f1"] == pytest.approx(expected["lag_adjusted_f1"])
    assert result["backtest_inzone"] == pytest.approx(expected["in_zone_percentage"])
