"""LightGBM baseline with well-grouped CV and fold-local preprocessing."""
from __future__ import annotations

import logging
from typing import Any, Optional

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


class LightGBMBaseline:
    """LightGBM classifier with GroupKFold by ``WELL_ID``."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.models: list[lgb.LGBMClassifier] = []
        self.scalers: list[StandardScaler] = []
        self.label_encoder = LabelEncoder()
        self.feature_names: list[str] = []

    def _make_estimator(self) -> lgb.LGBMClassifier:
        m = self.cfg.model
        return lgb.LGBMClassifier(
            n_estimators=m.n_estimators,
            learning_rate=m.learning_rate,
            num_leaves=m.num_leaves,
            max_depth=m.max_depth,
            min_child_samples=m.min_child_samples,
            subsample=m.subsample,
            colsample_bytree=m.colsample_bytree,
            reg_alpha=m.reg_alpha,
            reg_lambda=m.reg_lambda,
            n_jobs=m.n_jobs,
            random_state=m.random_state,
            verbose=-1,
        )

    def _aligned_proba(self, estimator: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
        """Align fold-specific classes to the global label encoder."""
        raw = estimator.predict_proba(X)
        aligned = np.zeros((len(X), len(self.label_encoder.classes_)), dtype=float)
        classes = np.asarray(estimator.classes_, dtype=int)
        aligned[:, classes] = raw
        return aligned

    def _validated_features(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [name for name in self.feature_names if name not in X.columns]
        if missing:
            raise ValueError(f"Missing model features: {missing}")
        return X.loc[:, self.feature_names]

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
        run_name: Optional[str] = None,
    ) -> "LightGBMBaseline":
        """Train with well-grouped folds and scalers fitted on training rows only."""
        from src.eval.metrics import aggregate_well_metrics

        if X.empty or len(X) != len(y) or len(X) != len(groups):
            raise ValueError("X, y, and groups must be non-empty and have equal lengths")
        if y.isna().any() or groups.isna().any():
            raise ValueError("Labels and groups must not contain missing values")
        n_splits = self.cfg.training.n_splits
        if n_splits < 2 or groups.nunique() < n_splits:
            raise ValueError("n_splits requires at least that many distinct wells")

        self.feature_names = list(X.columns)
        self.models = []
        self.scalers = []
        y_enc = self.label_encoder.fit_transform(y)
        gkf = GroupKFold(n_splits=n_splits)
        oof_preds = np.zeros((len(X), len(self.label_encoder.classes_)))

        with mlflow.start_run(run_name=run_name or "baseline"):
            mlflow.log_params({
                "n_estimators": self.cfg.model.n_estimators,
                "learning_rate": self.cfg.model.learning_rate,
                "num_leaves": self.cfg.model.num_leaves,
                "n_splits": n_splits,
            })

            for fold, (train_idx, val_idx) in enumerate(
                gkf.split(X, y_enc, groups=groups)
            ):
                X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_val = y_enc[train_idx], y_enc[val_idx]
                scaler = StandardScaler()
                X_tr_scaled = pd.DataFrame(
                    scaler.fit_transform(X_tr), index=X_tr.index, columns=X.columns
                )
                X_val_scaled = pd.DataFrame(
                    scaler.transform(X_val), index=X_val.index, columns=X.columns
                )

                estimator = self._make_estimator()
                estimator.fit(
                    X_tr_scaled,
                    y_tr,
                    eval_set=[(X_val_scaled, y_val)],
                    callbacks=[
                        lgb.early_stopping(
                            self.cfg.training.early_stopping_rounds, verbose=False
                        ),
                        lgb.log_evaluation(period=-1),
                    ],
                )
                self.models.append(estimator)
                self.scalers.append(scaler)

                fold_proba = self._aligned_proba(estimator, X_val_scaled)
                oof_preds[val_idx] = fold_proba
                fold_pred_labels = self.label_encoder.inverse_transform(
                    fold_proba.argmax(axis=1)
                )
                fold_true_labels = self.label_encoder.inverse_transform(y_val)
                fold_metrics = aggregate_well_metrics(
                    fold_true_labels, fold_pred_labels, groups.iloc[val_idx]
                )
                f1 = fold_metrics["lag_adjusted_f1"]
                izp = fold_metrics["in_zone_percentage"]
                mlflow.log_metrics({"fold_f1": f1, "fold_inzone": izp}, step=fold)
                logger.info("Fold %d: f1=%.4f in_zone=%.4f", fold, f1, izp)

            oof_labels = self.label_encoder.inverse_transform(oof_preds.argmax(axis=1))
            true_labels = self.label_encoder.inverse_transform(y_enc)
            overall = aggregate_well_metrics(true_labels, oof_labels, groups)
            final_f1 = overall["lag_adjusted_f1"]
            final_izp = overall["in_zone_percentage"]
            mlflow.log_metrics({"oof_f1": final_f1, "oof_inzone": final_izp})
            logger.info("OOF: f1=%.4f in_zone=%.4f", final_f1, final_izp)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Average class-aligned probabilities using each fold's own scaler."""
        if not self.models or len(self.models) != len(self.scalers):
            raise RuntimeError("Model not fitted yet")
        X = self._validated_features(X)
        probas = []
        for estimator, scaler in zip(self.models, self.scalers, strict=True):
            scaled = pd.DataFrame(
                scaler.transform(X), index=X.index, columns=X.columns
            )
            probas.append(self._aligned_proba(estimator, scaled))
        return np.mean(probas, axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return hard class predictions from averaged probabilities."""
        encoded = self.predict_proba(X).argmax(axis=1)
        return self.label_encoder.inverse_transform(encoded)
