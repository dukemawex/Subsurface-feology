"""LightGBM baseline model with GroupKFold CV and MLflow logging."""
from __future__ import annotations

import logging
from typing import Any, Optional

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class LightGBMBaseline:
    """LightGBM model for lithology classification / in-zone prediction.

    Exposes predict_proba() as required.
    Uses GroupKFold by WELL_ID — random KFold is forbidden.
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.models: list[lgb.LGBMClassifier] = []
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

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
        run_name: Optional[str] = None,
    ) -> "LightGBMBaseline":
        """Train with GroupKFold cross-validation, log metrics to MLflow.

        Parameters
        ----------
        X:
            Feature matrix.
        y:
            Target labels.
        groups:
            WELL_ID series (same length as X/y) for GroupKFold.
        run_name:
            MLflow run name.
        """
        from src.eval.metrics import lag_adjusted_f1, in_zone_percentage

        self.feature_names = list(X.columns)
        y_enc = self.label_encoder.fit_transform(y)

        gkf = GroupKFold(n_splits=self.cfg.training.n_splits)
        oof_preds = np.zeros((len(X), len(self.label_encoder.classes_)))

        with mlflow.start_run(run_name=run_name or "baseline"):
            mlflow.log_params({
                "n_estimators": self.cfg.model.n_estimators,
                "learning_rate": self.cfg.model.learning_rate,
                "num_leaves": self.cfg.model.num_leaves,
                "n_splits": self.cfg.training.n_splits,
            })

            for fold, (train_idx, val_idx) in enumerate(
                gkf.split(X, y_enc, groups=groups)
            ):
                X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_val = y_enc[train_idx], y_enc[val_idx]

                estimator = self._make_estimator()
                estimator.fit(
                    X_tr, y_tr,
                    eval_set=[(X_val, y_val)],
                    callbacks=[
                        lgb.early_stopping(
                            self.cfg.training.early_stopping_rounds, verbose=False
                        ),
                        lgb.log_evaluation(period=-1),
                    ],
                )
                self.models.append(estimator)

                fold_proba = estimator.predict_proba(X_val)
                oof_preds[val_idx] = fold_proba

                fold_pred_labels = self.label_encoder.inverse_transform(
                    fold_proba.argmax(axis=1)
                )
                fold_true_labels = self.label_encoder.inverse_transform(y_val)

                f1 = lag_adjusted_f1(fold_true_labels, fold_pred_labels)
                izp = in_zone_percentage(fold_true_labels, fold_pred_labels)
                mlflow.log_metrics(
                    {"fold_f1": f1, "fold_inzone": izp}, step=fold
                )
                logger.info("Fold %d — f1=%.4f  in_zone=%.4f", fold, f1, izp)

            # Overall OOF metrics
            oof_labels = self.label_encoder.inverse_transform(oof_preds.argmax(axis=1))
            true_labels = self.label_encoder.inverse_transform(y_enc)
            final_f1 = lag_adjusted_f1(true_labels, oof_labels)
            final_izp = in_zone_percentage(true_labels, oof_labels)
            mlflow.log_metrics({"oof_f1": final_f1, "oof_inzone": final_izp})
            logger.info("OOF — f1=%.4f  in_zone=%.4f", final_f1, final_izp)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return averaged probability predictions over all fold models."""
        if not self.models:
            raise RuntimeError("Model not fitted yet.")
        probas = np.mean(
            [m.predict_proba(X) for m in self.models], axis=0
        )
        return probas

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return hard class predictions (argmax of predict_proba)."""
        proba = self.predict_proba(X)
        encoded = proba.argmax(axis=1)
        return self.label_encoder.inverse_transform(encoded)
