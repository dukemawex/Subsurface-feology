"""FastAPI server for real-time geosteering inference."""
from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Geosteering ML API",
    description="Real-time subsurface lithology and in-zone prediction.",
    version="0.2.0",
)

_models: dict[str, Any] = {}


@app.on_event("startup")
async def _load_models() -> None:
    """Load trusted pickled models from ``MODEL_DIR``."""
    model_dir = Path(os.environ.get("MODEL_DIR", "models"))
    if not model_dir.exists():
        logger.warning("MODEL_DIR %s does not exist; no models loaded", model_dir)
        return
    for model_path in model_dir.glob("*.pkl"):
        try:
            # Pickle is used only for trusted artifacts from the authenticated model store.
            with model_path.open("rb") as handle:
                model = pickle.load(handle)
            _models[model_path.stem] = model
            logger.info("Loaded model: %s", model_path.stem)
        except Exception as exc:
            logger.error("Failed to load model %s: %s", model_path, exc)


class LogSample(BaseModel):
    """Single depth sample of well log measurements."""

    model_config = ConfigDict(extra="forbid")

    depth: float = Field(..., allow_inf_nan=False, description="Measured depth (m)")
    GR: Optional[float] = Field(None, allow_inf_nan=False)
    RHOB: Optional[float] = Field(None, allow_inf_nan=False)
    NPHI: Optional[float] = Field(None, allow_inf_nan=False)
    DT: Optional[float] = Field(None, allow_inf_nan=False)
    RDEP: Optional[float] = Field(None, allow_inf_nan=False)
    RSHA: Optional[float] = Field(None, allow_inf_nan=False)


class PredictRequest(BaseModel):
    """Inference request containing depth-sorted samples for one well."""

    model_config = ConfigDict(extra="forbid")

    well_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    samples: list[LogSample] = Field(..., min_length=1, max_length=4096)
    model_name: str = Field(default="baseline", min_length=1, max_length=128)


class PredictResponse(BaseModel):
    well_id: str
    predictions: list[dict]


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "models_loaded": list(_models)}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    """Build the training feature pipeline and run a compatible fitted model."""
    model = _models.get(request.model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model_name}' not found. Available: {list(_models)}",
        )
    if not hasattr(model, "feature_names") or not hasattr(model, "cfg"):
        raise HTTPException(
            status_code=400,
            detail="This model does not support raw-sample inference",
        )

    depths = [sample.depth for sample in request.samples]
    if any(later <= earlier for earlier, later in zip(depths, depths[1:], strict=False)):
        raise HTTPException(status_code=422, detail="Sample depths must be strictly increasing")

    import pandas as pd

    from src.data.preprocessor import preprocess_well
    from src.features.cross_channel import build_feature_matrix

    rows = [sample.model_dump() for sample in request.samples]
    df = pd.DataFrame(rows).rename(columns={"depth": "DEPTH"})
    df.insert(0, "WELL_ID", request.well_id)
    curves = list(model.cfg.features.log_curves)
    lag_depths = list(model.cfg.features.lag_depths)
    window_sizes = list(model.cfg.features.window_sizes)
    # Requests are already depth-ordered streams; do not interpolate future
    # measurements or silently move samples onto a different depth grid.
    processed = preprocess_well(df, None, curves, lag_depths, align=False)
    featured = build_feature_matrix(
        processed,
        curves=curves,
        window_sizes=window_sizes,
        lag_depths=lag_depths,
    )
    missing = [name for name in model.feature_names if name not in featured.columns]
    if missing:
        logger.error("Model feature pipeline mismatch: %s", missing)
        raise HTTPException(status_code=500, detail="Model feature pipeline is incompatible")
    X = featured[model.feature_names].replace([np.inf, -np.inf], np.nan).fillna(0)

    try:
        proba = np.asarray(model.predict_proba(X))
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc
    if proba.ndim != 2 or proba.shape[0] != len(request.samples):
        raise HTTPException(status_code=500, detail="Model returned an invalid probability shape")
    classes = (
        list(model.label_encoder.classes_)
        if hasattr(model, "label_encoder")
        else [str(index) for index in range(proba.shape[1])]
    )
    if proba.shape[1] != len(classes):
        raise HTTPException(status_code=500, detail="Model returned an invalid probability shape")

    predictions = []
    for index, sample in enumerate(request.samples):
        row_proba = proba[index]
        predictions.append({
            "depth": sample.depth,
            "predicted_label": classes[int(row_proba.argmax())],
            "probabilities": [
                {"label": class_name, "probability": float(probability)}
                for class_name, probability in zip(classes, row_proba, strict=True)
            ],
        })
    return PredictResponse(well_id=request.well_id, predictions=predictions)


@app.get("/models")
async def list_models() -> dict:
    return {"models": list(_models)}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)
