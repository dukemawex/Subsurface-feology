"""Fold-local preprocessing tests using a fake LightGBM estimator."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import src.models.baseline as baseline_module
from src.models.baseline import LightGBMBaseline


class FakeEstimator:
    def __init__(self, classes=(0, 1)):
        self.classes_ = np.asarray(classes)

    def fit(self, X, y, eval_set, callbacks):
        return self

    def predict_proba(self, X):
        if np.array_equal(self.classes_, [0, 1]):
            return np.tile(np.array([[0.8, 0.2]]), (len(X), 1))
        return np.tile(np.array([[0.25, 0.75]]), (len(X), 1))


def config():
    return SimpleNamespace(
        model=SimpleNamespace(n_estimators=10, learning_rate=0.1, num_leaves=7),
        training=SimpleNamespace(n_splits=2, early_stopping_rounds=2),
    )


def mock_mlflow(monkeypatch):
    monkeypatch.setattr(baseline_module.mlflow, "start_run", lambda **kwargs: nullcontext())
    monkeypatch.setattr(baseline_module.mlflow, "log_params", lambda *args, **kwargs: None)
    monkeypatch.setattr(baseline_module.mlflow, "log_metrics", lambda *args, **kwargs: None)


def test_each_fold_scaler_uses_only_training_wells(monkeypatch):
    mock_mlflow(monkeypatch)
    X = pd.DataFrame({"GR": [0.0, 2.0, 10.0, 12.0, 20.0, 22.0, 30.0, 32.0]})
    y = pd.Series(["A", "B"] * 4)
    groups = pd.Series(np.repeat(["a", "b", "c", "d"], 2))
    model = LightGBMBaseline(config())
    monkeypatch.setattr(model, "_make_estimator", lambda: FakeEstimator())
    model.fit(X, y, groups)

    expected_means = []
    for train_idx, _ in GroupKFold(n_splits=2).split(X, y, groups):
        expected_means.append(X.iloc[train_idx]["GR"].mean())
    actual_means = [scaler.mean_[0] for scaler in model.scalers]
    assert actual_means == pytest.approx(expected_means)
    assert len(model.models) == len(model.scalers) == 2


def test_prediction_aligns_rare_classes_and_applies_fold_scaler():
    model = LightGBMBaseline(config())
    model.feature_names = ["GR"]
    model.label_encoder.fit(["A", "B", "C"])
    estimator = FakeEstimator(classes=(0, 2))
    model.models = [estimator]
    model.scalers = [StandardScaler().fit(np.array([[0.0], [2.0]]))]
    result = model.predict_proba(pd.DataFrame({"GR": [1.0]}))
    assert result.shape == (1, 3)
    assert result[0, 0] == pytest.approx(0.25)
    assert result[0, 1] == 0
    assert result[0, 2] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="Missing model features"):
        model.predict_proba(pd.DataFrame({"OTHER": [1.0]}))
