"""FastAPI serving layer for KKBox churn prediction with SHAP explainability & Prometheus metrics."""

from contextlib import asynccontextmanager
from typing import Any

import mlflow
import mlflow.lightgbm
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

from src.config import settings
from src.features.build_features import FEATURE_COLUMNS
from src.models.explain import compute_top_k_shap
from src.models.train import MODEL_NAME
from src.serving.schemas import CustomerFeatures, HealthResponse, PredictionResponse

state: dict[str, Any] = {
    "model": None,
    "explainer": None,
}


def load_model_into_state() -> None:
    """Load the @production LightGBM model and initialize SHAP TreeExplainer."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model_uri = f"models:/{MODEL_NAME}@production"
    model = mlflow.lightgbm.load_model(model_uri)
    state["model"] = model
    state["explainer"] = shap.TreeExplainer(model)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_model_into_state()
    except Exception as exc:
        print(f"Warning: could not load model on startup ({exc}). /predict will return 503.")
    yield


app = FastAPI(
    title="KKBox Churn XAI Prediction API",
    version="0.1.0",
    description="Real-time churn probability and top-k SHAP explanations powered by LightGBM + MLflow.",
    lifespan=lifespan,
)

# Expose Prometheus metrics at /metrics
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    """Friendly landing endpoint with links to API routes."""
    return {
        "service": "KKBox Churn XAI Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "metrics": "/metrics",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Check service and model readiness."""
    return HealthResponse(
        status="ok",
        model_loaded=state["model"] is not None,
        model_name=MODEL_NAME,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures, top_k: int = 3) -> PredictionResponse:
    """Predict churn probability and return top-k SHAP feature drivers."""
    model = state["model"]
    explainer = state["explainer"]
    if model is None or explainer is None:
        raise HTTPException(status_code=503, detail="Production model is not loaded.")

    data = payload.model_dump()
    X = pd.DataFrame([data])[FEATURE_COLUMNS]

    prob = float(model.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)
    drivers = compute_top_k_shap(explainer, X, top_k=top_k)[0]

    return PredictionResponse(
        churn_probability=round(prob, 4),
        predicted_churn=pred,
        model_name=MODEL_NAME,
        top_shap_drivers=drivers,
    )
