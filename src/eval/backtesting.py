"""Causal rolling inference over well-grouped, held-out test wells.

This simulates depth-by-depth inference only. It does not claim that GroupKFold
training folds are temporal predecessors of a test well.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.eval.metrics import aggregate_well_metrics

logger = logging.getLogger(__name__)


def rolling_predict(
    model,
    well_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    chunk_size: int = 1,
) -> pd.DataFrame:
    """Run causal depth-by-depth prediction for a single preprocessed well."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    missing = [column for column in [*feature_cols, label_col, "DEPTH"] if column not in well_df]
    if missing:
        raise ValueError(f"Well dataframe is missing columns: {missing}")
    well_df = well_df.sort_values("DEPTH").reset_index(drop=True)
    if well_df.empty:
        return pd.DataFrame(columns=["DEPTH", "y_true", "y_pred"])
    results = []

    for index in range(0, len(well_df), chunk_size):
        chunk = well_df.iloc[index : index + chunk_size]
        X_chunk = chunk[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        proba = np.asarray(model.predict_proba(X_chunk))
        if proba.ndim != 2 or proba.shape[0] != len(chunk):
            raise ValueError("model.predict_proba returned an invalid shape")
        classes = np.asarray(model.label_encoder.classes_)
        if proba.shape[1] != len(classes):
            raise ValueError("Probability columns do not match model classes")

        for row_index, (_, row) in enumerate(chunk.iterrows()):
            result_row: dict = {
                "DEPTH": row["DEPTH"],
                "y_true": row[label_col],
                "y_pred": model.label_encoder.inverse_transform([proba[row_index].argmax()])[0],
            }
            for class_index, class_name in enumerate(classes):
                result_row[f"proba_{class_name}"] = proba[row_index, class_index]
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
    """Run rolling inference and aggregate metrics within each test well."""
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []

    with mlflow.start_run(run_name=run_name, nested=True):
        for well_index, well_df in enumerate(test_wells):
            well_id = (
                str(well_df["WELL_ID"].iloc[0])
                if "WELL_ID" in well_df.columns and not well_df.empty
                else f"well_{well_index}"
            )
            logger.info("Backtesting well %s (%d rows)", well_id, len(well_df))
            result_df = rolling_predict(model, well_df, feature_cols, label_col, chunk_size)
            valid = result_df.dropna(subset=["y_true"])
            if valid.empty:
                logger.warning("Well %s has no ground-truth labels", well_id)
                continue

            y_true = valid["y_true"].to_numpy()
            y_pred = valid["y_pred"].to_numpy()
            groups = np.repeat(well_id, len(valid))
            all_true.append(y_true)
            all_pred.append(y_pred)
            all_groups.append(groups)

            well_metrics = aggregate_well_metrics(y_true, y_pred, groups)
            safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", well_id)
            mlflow.log_metrics(
                {
                    f"well_{safe_id}_f1": well_metrics["lag_adjusted_f1"],
                    f"well_{safe_id}_inzone": well_metrics["in_zone_percentage"],
                }
            )

        if not all_true:
            logger.error("No valid test wells for backtesting")
            return {}

        aggregate = aggregate_well_metrics(
            np.concatenate(all_true), np.concatenate(all_pred), np.concatenate(all_groups)
        )
        metrics = {
            "backtest_f1": aggregate["lag_adjusted_f1"],
            "backtest_inzone": aggregate["in_zone_percentage"],
        }
        mlflow.log_metrics(metrics)
        logger.info("Aggregate backtest: %s", metrics)
    return metrics


def main() -> None:
    """Evaluate a trusted locally supplied pickled model and test-well list."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--feature-cols", required=True)
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--chunk-size", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args()

    # Only load pickle artifacts from a trusted, authenticated data source.
    with args.model.open("rb") as handle:
        model = pickle.load(handle)
    with args.data.open("rb") as handle:
        test_wells = pickle.load(handle)
    if not isinstance(test_wells, list) or not all(
        isinstance(well, pd.DataFrame) for well in test_wells
    ):
        raise ValueError("--data must contain a pickled list of pandas DataFrames")
    feature_cols = [column.strip() for column in args.feature_cols.split(",") if column.strip()]
    if not feature_cols:
        raise ValueError("--feature-cols must contain at least one column")

    metrics = run_backtest(
        model,
        test_wells,
        feature_cols,
        args.label_col,
        chunk_size=args.chunk_size,
    )
    if not metrics:
        raise ValueError("Backtest produced no metrics")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
