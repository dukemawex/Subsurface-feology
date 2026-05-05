"""Causal rolling backtest: model sees only data up to current MD.

The backtest simulates real-time geosteering by processing wells depth by
depth. For each test well, the model was trained exclusively on wells that
come *before* it in the split order (GroupKFold groups).
"""
from __future__ import annotations

import logging
from typing import Callable

import mlflow
import numpy as np
import pandas as pd

from src.eval.metrics import in_zone_percentage, lag_adjusted_f1

logger = logging.getLogger(__name__)


def rolling_predict(
    model,
    well_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    chunk_size: int = 1,
) -> pd.DataFrame:
    """Simulate causal depth-by-depth prediction for a single well.

    Parameters
    ----------
    model:
        Fitted model with predict_proba(X) method.
    well_df:
        Preprocessed well DataFrame (sorted by DEPTH ascending).
    feature_cols:
        Columns to use as features.
    label_col:
        Column containing ground-truth labels.
    chunk_size:
        Number of depth samples processed per inference call.

    Returns
    -------
    DataFrame with columns: DEPTH, y_true, y_pred, proba_* for each class.
    """
    well_df = well_df.sort_values("DEPTH").reset_index(drop=True)
    results = []

    for i in range(0, len(well_df), chunk_size):
        # Only rows up to current depth (causal)
        chunk = well_df.iloc[i: i + chunk_size]
        X_chunk = chunk[feature_cols].fillna(0)
        proba = model.predict_proba(X_chunk)

        for j, (_, row) in enumerate(chunk.iterrows()):
            result_row: dict = {
                "DEPTH": row["DEPTH"],
                "y_true": row.get(label_col, np.nan),
                "y_pred": model.label_encoder.inverse_transform(
                    [proba[j].argmax()]
                )[0],
            }
            for k, cls in enumerate(model.label_encoder.classes_):
                result_row[f"proba_{cls}"] = proba[j, k]
            results.append(result_row)

    return pd.DataFrame(results)


def run_backtest(
    model,
    test_wells: list[pd.DataFrame],
    feature_cols: list[str],
    label_col: str,
    run_name: str = "backtest",
    chunk_size: int = 1,
) -> dict[str, float]:
    """Run causal rolling backtest over all test wells.

    Logs per-well and aggregate metrics to MLflow.

    Parameters
    ----------
    model:
        Fitted model with predict_proba() and label_encoder attributes.
    test_wells:
        List of preprocessed test well DataFrames.
    feature_cols:
        Feature columns for inference.
    label_col:
        Ground-truth label column name.
    run_name:
        MLflow run name.
    chunk_size:
        Inference chunk size (depth samples per call).

    Returns
    -------
    dict with aggregate metrics.
    """
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    with mlflow.start_run(run_name=run_name, nested=True):
        for well_df in test_wells:
            well_id = (
                well_df["WELL_ID"].iloc[0]
                if "WELL_ID" in well_df.columns
                else "unknown"
            )
            logger.info("Backtesting well %s (%d rows)", well_id, len(well_df))

            result_df = rolling_predict(
                model, well_df, feature_cols, label_col, chunk_size
            )
            valid = result_df.dropna(subset=["y_true"])
            if valid.empty:
                logger.warning("Well %s has no ground-truth labels", well_id)
                continue

            y_true = valid["y_true"].values
            y_pred = valid["y_pred"].values
            all_true.append(y_true)
            all_pred.append(y_pred)

            well_f1 = lag_adjusted_f1(y_true, y_pred)
            well_izp = in_zone_percentage(y_true, y_pred)
            mlflow.log_metrics(
                {
                    f"well_{well_id}_f1": well_f1,
                    f"well_{well_id}_inzone": well_izp,
                }
            )
            logger.info(
                "Well %s — f1=%.4f  in_zone=%.4f", well_id, well_f1, well_izp
            )

        if not all_true:
            logger.error("No valid test wells for backtesting.")
            return {}

        agg_true = np.concatenate(all_true)
        agg_pred = np.concatenate(all_pred)
        agg_f1 = lag_adjusted_f1(agg_true, agg_pred)
        agg_izp = in_zone_percentage(agg_true, agg_pred)

        mlflow.log_metrics({"backtest_f1": agg_f1, "backtest_inzone": agg_izp})
        logger.info("Aggregate backtest — f1=%.4f  in_zone=%.4f", agg_f1, agg_izp)

    return {"backtest_f1": agg_f1, "backtest_inzone": agg_izp}
