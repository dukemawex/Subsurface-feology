# Subsurface-feology

Well-grouped geosteering models for lithology, in-zone classification, and look-ahead regression. The project requires real Volve/FORCE 2020 well data for training and evaluation. Small synthetic DataFrames appear only in unit-test fixtures; they are never valid evidence of model performance.

## Data and setup

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
dvc pull
```

Place real inputs under `data/raw/`: FORCE 2020 CSV at `data/raw/force2020/train.csv` and Volve LAS files under `data/raw/volve/`. Raw data and generated models are gitignored. DVC and MLflow credentials must come from environment variables or CI secrets.

## Training

```bash
make train EXP=baseline
make train EXP=tcn
make train EXP=lookahead
```

All model selection uses `GroupKFold` by `WELL_ID`. Scalers are fitted independently on each fold's training rows, not on the full dataset. Rolling and lag features use past samples only. Training writes a trusted local model pickle and feature metadata under `models/`; these artifacts are not committed.

## Evaluation and reports

Evaluation requires a fitted model and a pickled list of preprocessed test-well DataFrames from a trusted source. Pickle files can execute code when loaded, so never use untrusted artifacts.

```bash
export FEATURE_COLS=$(python -c 'import json; print(",".join(json.load(open("models/baseline.json"))["feature_cols"]))')
make eval MODEL=models/baseline.pkl DATA=/secure/path/test_wells.pkl \
  FEATURE_COLS="$FEATURE_COLS" LABEL_COL=LITHOLOGY
make report
```

The command reads the complete `feature_cols` list from the corresponding `models/*.json` metadata file. Evaluation writes `reports/metrics.json`; the report command reads those measured values and fails if they are missing or invalid. It never creates a placeholder report. The evaluation workflow is manual and requires explicit artifact paths. Rolling backtests simulate causal inference but do not claim that well-grouped training folds are temporal predecessors.

## Offline verification

```bash
make lint
make test
python -m compileall -q src tests
```

Push CI runs Ruff, Black, syntax compilation, and offline pytest tests with fake estimators and mocked MLflow. It does not pull well data, train deep models, call external services, or publish performance claims. Real-data training and evaluation remain separate manually authorized workflows.

## Inference API

```bash
MODEL_DIR=models uvicorn src.api.server:app --reload
```

The API loads only trusted model pickles, builds the engineered feature pipeline, validates depth ordering and probability shapes, and rejects models that do not support raw-sample inference.
