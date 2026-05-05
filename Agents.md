# AGENTS.md — rogii-geosteering-ml

## Mission
Build production-grade ML models that predict subsurface geology along
horizontal wellbores in real time using only real LWD/wireline well log
data. Three tasks: (A) at-bit lithology classification, (B) in-zone
binary prediction, (C) look-ahead formation boundary regression with
calibrated uncertainty. No synthetic data at any stage.

## Real Data Sources
- Volve field: data/raw/volve/ (LAS files from Equinor open dataset)
- FORCE 2020: data/raw/force2020/ (118 wells, CSV, from Kaggle)
- NLOG Netherlands: data/raw/nlog/ (LAS, if downloaded)
Parse all LAS files with `lasio`. Parse FORCE CSV with pandas.
Never generate, simulate, or augment with synthetic sequences.

## Stack
Python 3.11 · PyTorch 2.x · LightGBM · scikit-learn · MAPIE
DVC (S3 remote) · MLflow · FastAPI · GitHub Actions

## Absolute Rules
1. GroupKFold by WELL_ID always. Random KFold is forbidden on well data.
2. Features computed only from past depth samples — zero future leakage.
3. data/raw/ is gitignored. Data lives in DVC remote. Run `dvc pull`.
4. Every model exposes predict_proba(). No hard-output-only models.
5. Configs in configs/. Use Hydra. No hardcoded hyperparameters.
6. Primary metrics: in_zone_percentage() and lag_adjusted_f1() in
   src/eval/metrics.py. Log both to MLflow on every run.
7. Backtesting is rolling and causal: model sees only data up to
   current MD. Implemented in src/eval/backtesting.py.
8. All secrets (API keys, DVC remote creds) come from environment
   variables only. Never hardcode credentials anywhere.

## Commands
make train EXP=baseline   → train baseline LightGBM
make train EXP=tcn        → train TCN sequence model
make train EXP=lookahead  → train Seq2Seq look-ahead Transformer
make eval                 → rolling backtest on test wells
make report               → generate reports/eval_report.html
make lint                 → ruff + black
pytest tests/             → unit tests

## Current Build Order
1. src/data/loader.py        — LAS → cleaned DataFrame
2. src/data/preprocessor.py  — depth alignment, normalization, lag features
3. src/features/             — window stats, spatial, cross-channel ratios
4. src/models/baseline.py    — LightGBM, GroupKFold, MLflow logging
5. src/eval/metrics.py       — in_zone_percentage, lag_adjusted_f1, picp
6. src/eval/backtesting.py   — causal rolling well backtest
7. src/models/sequence.py    — TCN
8. src/models/lookahead.py   — Seq2Seq Transformer + conformal wrapper
9. src/api/server.py         — FastAPI real-time inference endpoint
10. .github/workflows/       — train.yml, eval.yml, lint.yml
