"""Training entry point — invoked by `make train EXP=<experiment>`."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.data.loader import load_all_wells
from src.data.preprocessor import preprocess_dataset
from src.features.cross_channel import build_feature_matrix

logger = logging.getLogger(__name__)


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return all feature columns (base + engineered) excluding metadata."""
    exclude = {
        "WELL_ID",
        "DEPTH",
        "LITHOLOGY",
        "FORCE_2020_LITHOFACIES_LITHOLOGY",
        "IN_ZONE",
        "FORMATION_TOP",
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
    # Models fit fresh scalers inside each GroupKFold training fold. Fitting
    # here would leak validation-well distributions into every fold.
    processed_wells, _ = preprocess_dataset(
        wells,
        curves=curves,
        lag_depths=lag_depths,
        fit_scaler_flag=False,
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
    if task not in label_col_map:
        raise ValueError(f"Unknown experiment task: {task}")
    label_col = label_col_map[task]

    # Combine all wells
    combined = pd.concat(featured_wells, ignore_index=True)
    if label_col not in combined.columns:
        raise ValueError(f"Configured label column is missing: {label_col}")
    combined = combined.dropna(subset=[label_col])
    if combined.empty:
        raise ValueError(f"No labeled rows are available for {label_col}")

    feature_cols = _get_feature_cols(combined)
    X = combined[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    groups = combined["WELL_ID"]

    exp_name = cfg.experiment.name

    if exp_name == "baseline":
        from src.models.baseline import LightGBMBaseline

        y = combined[label_col]
        model = LightGBMBaseline(cfg)
        model.fit(X, y, groups=groups, run_name="baseline_train")
        fitted_model = model
        logger.info("Baseline training complete.")

    elif exp_name == "tcn":
        from src.models.sequence import TCNTrainer

        trainer = TCNTrainer(cfg)
        trainer.fit(featured_wells, feature_cols=feature_cols, label_col=label_col)
        fitted_model = trainer
        logger.info("TCN training complete.")

    elif exp_name == "lookahead":
        from src.models.lookahead import ConformalLookAhead

        trainer = ConformalLookAhead(cfg)
        trainer.fit(featured_wells, feature_cols=feature_cols, target_col=label_col)
        fitted_model = trainer
        logger.info("Look-ahead training complete.")

    else:
        raise ValueError(f"Unknown experiment: {exp_name}")

    artifact_dir = Path("models")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with (artifact_dir / f"{exp_name}.pkl").open("wb") as handle:
        pickle.dump(fitted_model, handle)
    metadata = {
        "experiment": exp_name,
        "task": task,
        "label_col": label_col,
        "feature_cols": feature_cols,
        "log_curves": curves,
        "lag_depths": lag_depths,
        "window_sizes": window_sizes,
        "scaling": "fold-local",
    }
    (artifact_dir / f"{exp_name}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
