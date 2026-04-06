"""FastAPI service that loads the trained model and serves predictions."""
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

app = FastAPI(title="Iris classifier API", version="1.0.0")
_artifact = None


def load_artifact():
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.is_file():
            raise RuntimeError(
                f"Missing {MODEL_PATH.name}. Run: python train_model.py"
            )
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


class PredictRequest(BaseModel):
    sepal_length: float = Field(..., ge=0, description="cm")
    sepal_width: float = Field(..., ge=0, description="cm")
    petal_length: float = Field(..., ge=0, description="cm")
    petal_width: float = Field(..., ge=0, description="cm")


class PredictResponse(BaseModel):
    predicted_class: str
    probabilities: dict[str, float]


@app.get("/", include_in_schema=False)
def root():
    """Open the API in a browser without a bare 404 on `/`."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    """Liveness / readiness style endpoint."""
    try:
        art = load_artifact()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return {
        "status": "ok",
        "feature_names": list(art["feature_names"]),
        "classes": list(art["target_names"]),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    """Return class label and per-class probabilities."""
    art = load_artifact()
    model = art["model"]
    names: list[str] = list(art["target_names"])

    x = np.array(
        [
            [
                body.sepal_length,
                body.sepal_width,
                body.petal_length,
                body.petal_width,
            ]
        ],
        dtype=float,
    )

    try:
        idx = int(model.predict(x)[0])
        proba = model.predict_proba(x)[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}") from e

    probs = {names[i]: float(proba[i]) for i in range(len(names))}
    return PredictResponse(predicted_class=names[idx], probabilities=probs)
