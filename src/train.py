"""Training entry point — invoked by `make train EXP=<experiment>`."""
from __future__ import annotations

import logging
import os

import hydra
import mlflow
import pandas as pd
from omegaconf import DictConfig

from src.data.loader import load_all_wells
from src.data.preprocessor import preprocess_dataset
from src.features.cross_channel import build_feature_matrix

logger = logging.getLogger(__name__)


def _get_feature_cols(df: pd.DataFrame, base_curves: list[str]) -> list[str]:
    """Return all feature columns (base + engineered) excluding metadata."""
    exclude = {
        "WELL_ID", "DEPTH", "LITHOLOGY", "FORCE_2020_LITHOFACIES_LITHOLOGY",
        "IN_ZONE", "FORMATION_TOP",
    }
    return [c for c in df.columns if c not in exclude]


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    logger.info("Loading wells...")
    wells = load_all_wells(cfg)
    logger.info("Loaded %d wells total", len(wells))

    curves = list(cfg.features.log_curves)
    lag_depths = list(cfg.features.lag_depths)
    window_sizes = list(cfg.features.window_sizes)

    logger.info("Preprocessing...")
    processed_wells, scaler = preprocess_dataset(
        wells, curves=curves, lag_depths=lag_depths
    )

    logger.info("Building feature matrices...")
    featured_wells = [
        build_feature_matrix(w, curves=curves, window_sizes=window_sizes, lag_depths=lag_depths)
        for w in processed_wells
    ]

    # Determine label column based on task
    task = cfg.experiment.task
    label_col_map = {
        "lithology": "LITHOLOGY",
        "inzone": "IN_ZONE",
        "lookahead": "FORMATION_TOP",
    }
    label_col = label_col_map.get(task, "LITHOLOGY")

    # Combine all wells
    combined = pd.concat(featured_wells, ignore_index=True)
    combined = (
        combined.dropna(subset=[label_col])
        if label_col in combined.columns
        else combined
    )

    feature_cols = _get_feature_cols(combined, curves)
    X = combined[feature_cols].fillna(0)
    groups = combined["WELL_ID"]

    exp_name = cfg.experiment.name

    if exp_name == "baseline":
        from src.models.baseline import LightGBMBaseline

        y = combined[label_col] if label_col in combined.columns else combined.iloc[:, -1]
        model = LightGBMBaseline(cfg)
        model.fit(X, y, groups=groups, run_name="baseline_train")
        logger.info("Baseline training complete.")

    elif exp_name == "tcn":
        from src.models.sequence import TCNTrainer

        trainer = TCNTrainer(cfg)
        trainer.fit(featured_wells, feature_cols=feature_cols, label_col=label_col)
        logger.info("TCN training complete.")

    elif exp_name == "lookahead":
        from src.models.lookahead import ConformalLookAhead

        trainer = ConformalLookAhead(cfg)
        trainer.fit(featured_wells, feature_cols=feature_cols, target_col=label_col)
        logger.info("Look-ahead training complete.")

    else:
        raise ValueError(f"Unknown experiment: {exp_name}")


if __name__ == "__main__":
    main()
