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
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Geosteering ML API",
    description="Real-time subsurface lithology and in-zone prediction.",
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# Global model registry (loaded at startup)
# ---------------------------------------------------------------------------

_models: dict[str, Any] = {}


@app.on_event("startup")
async def _load_models() -> None:
    """Load serialized models from MODEL_DIR environment variable."""
    model_dir = Path(os.environ.get("MODEL_DIR", "models"))
    if not model_dir.exists():
        logger.warning("MODEL_DIR %s does not exist; no models loaded.", model_dir)
        return
    for model_path in model_dir.glob("*.pkl"):
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            name = model_path.stem
            _models[name] = model
            logger.info("Loaded model: %s", name)
        except Exception as exc:
            logger.error("Failed to load model %s: %s", model_path, exc)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class LogSample(BaseModel):
    """Single depth sample of well log measurements."""

    depth: float = Field(..., description="Measured depth (m)")
    GR: Optional[float] = Field(None, description="Gamma Ray (API)")
    RHOB: Optional[float] = Field(None, description="Bulk density (g/cc)")
    NPHI: Optional[float] = Field(None, description="Neutron porosity (v/v)")
    DT: Optional[float] = Field(None, description="Sonic transit time (us/ft)")
    RDEP: Optional[float] = Field(None, description="Deep resistivity (ohm.m)")
    RSHA: Optional[float] = Field(None, description="Shallow resistivity (ohm.m)")


class PredictRequest(BaseModel):
    """Inference request containing a sequence of log samples."""

    well_id: str = Field(..., description="Well identifier")
    samples: list[LogSample] = Field(
        ..., min_length=1, description="Log samples sorted by depth"
    )
    model_name: str = Field(default="baseline", description="Which model to use")


class ClassProbability(BaseModel):
    label: str
    probability: float


class PredictResponse(BaseModel):
    well_id: str
    predictions: list[dict]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "models_loaded": list(_models.keys())}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    """Run real-time prediction on a sequence of log samples."""
    model = _models.get(request.model_name)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model_name}' not found. "
            f"Available: {list(_models.keys())}",
        )

    import pandas as pd

    rows = [s.model_dump() for s in request.samples]
    df = pd.DataFrame(rows).rename(columns={"depth": "DEPTH"})
    df = df.fillna(0.0)

    # Drop non-feature columns
    feature_cols = [c for c in df.columns if c not in ("DEPTH",)]
    X = df[feature_cols]

    try:
        proba = model.predict_proba(X)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    predictions = []
    for i, sample in enumerate(request.samples):
        row_proba = proba[i]
        classes = (
            list(model.label_encoder.classes_)
            if hasattr(model, "label_encoder")
            else [str(j) for j in range(len(row_proba))]
        )
        predictions.append({
            "depth": sample.depth,
            "predicted_label": classes[int(row_proba.argmax())],
            "probabilities": [
                {"label": cls, "probability": float(p)}
                for cls, p in zip(classes, row_proba)
            ],
        })

    return PredictResponse(well_id=request.well_id, predictions=predictions)


@app.get("/models")
async def list_models() -> dict:
    """List available models."""
    return {"models": list(_models.keys())}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)
