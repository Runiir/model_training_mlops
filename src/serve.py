from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.common import PROJECT_ROOT, read_json

MODEL_BUNDLE_DIR = Path(os.environ.get("MODEL_BUNDLE_DIR", PROJECT_ROOT / "deployment" / "model_bundle"))
MODEL_PATH = MODEL_BUNDLE_DIR / "model.joblib"
METADATA_PATH = MODEL_BUNDLE_DIR / "metadata.json"

app = FastAPI(title="Wine classifier", version="1.0.0")


class PredictionRequest(BaseModel):
    rows: list[dict[str, float]] = Field(..., min_length=1)


def load_bundle() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing packaged model at {MODEL_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Missing metadata at {METADATA_PATH}")

    model = joblib.load(MODEL_PATH)
    metadata = read_json(METADATA_PATH)
    return model, metadata


@app.on_event("startup")
def startup_event() -> None:
    model, metadata = load_bundle()
    app.state.model = model
    app.state.metadata = metadata


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
    }


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    return app.state.metadata


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    feature_names = app.state.metadata["features"]
    frame = pd.DataFrame(request.rows)

    missing_features = [name for name in feature_names if name not in frame.columns]
    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features: {', '.join(missing_features)}",
        )

    ordered_frame = frame[feature_names]
    predictions = app.state.model.predict(ordered_frame).tolist()

    response: dict[str, Any] = {"predictions": predictions}
    if hasattr(app.state.model, "predict_proba"):
        response["probabilities"] = app.state.model.predict_proba(ordered_frame).tolist()

    return response
