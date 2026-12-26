"""Prefect Cloud flow: batch scoring -> top-k SHAP -> Neon Postgres logging -> drift report."""

from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm
import pandas as pd
import shap
from prefect import flow, task

from src.config import DATA_DIR, settings
from src.data.db import log_predictions_batch
from src.features.build_features import FEATURE_COLUMNS, build_features
from src.models.explain import compute_top_k_shap
from src.models.train import MODEL_NAME
from src.monitoring.drift import generate_drift_report


@task(name="load_production_model", retries=2, retry_delay_seconds=5)
def load_production_model() -> Any:
    """Load the @production LightGBM model from MLflow Model Registry."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model_uri = f"models:/{MODEL_NAME}@production"
    print(f"Loading model from {model_uri}")
    return mlflow.lightgbm.load_model(model_uri)


@task(name="score_and_explain_batch")
def score_and_explain_batch(
    model: Any,
    df_raw: pd.DataFrame,
    cutoff_date: str,
    batch_size: int = 200,
    top_k: int = 3,
    run_id: str = "batch",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Score a customer batch and compute top-k SHAP explanations."""
    sample_raw = df_raw.sample(n=min(batch_size, len(df_raw)), random_state=42)
    features = build_features(sample_raw, cutoff_date=cutoff_date)
    X = features[FEATURE_COLUMNS]

    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    explainer = shap.TreeExplainer(model)
    top_drivers = compute_top_k_shap(explainer, X, top_k=top_k)

    records = [
        {
            "run_id": run_id,
            "msno": str(msno),
            "churn_probability": float(prob),
            "predicted_churn": int(pred),
            "top_shap_drivers": drivers,
            "model_name": MODEL_NAME,
        }
        for msno, prob, pred, drivers in zip(
            sample_raw["msno"], probs, preds, top_drivers, strict=True
        )
    ]
    return features, records


@task(name="log_to_neon_postgres")
def persist_predictions(records: list[dict[str, Any]]) -> int:
    """Persist batch predictions and SHAP explanations to Neon Postgres."""
    inserted = log_predictions_batch(records)
    print(f"Inserted {inserted} prediction records into Neon Postgres.")
    return inserted


@task(name="run_drift_check")
def check_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    """Generate versioned JSON/HTML drift reports."""
    summary = generate_drift_report(ref_df, cur_df, FEATURE_COLUMNS)
    print(
        f"Drift report saved: {summary['html_report']} | "
        f"drifted_features={summary['drifted_feature_count']}"
    )
    return summary


@flow(name="kkbox-batch-inference-flow")
def batch_inference_flow(
    parquet_path: str | None = None,
    cutoff_date: str = "2017-03-31",
    batch_size: int = 200,
) -> dict[str, Any]:
    """Run batch scoring, Neon Postgres logging, and drift detection."""
    path = (
        Path(parquet_path) if parquet_path else DATA_DIR / "processed" / "kkbox_aggregated.parquet"
    )
    df_raw = pd.read_parquet(path)
    ref_features = build_features(
        df_raw.sample(n=min(5000, len(df_raw)), random_state=7), cutoff_date
    )

    model = load_production_model()
    cur_features, records = score_and_explain_batch(
        model=model,
        df_raw=df_raw,
        cutoff_date=cutoff_date,
        batch_size=batch_size,
        run_id="prefect-batch",
    )
    inserted = persist_predictions(records)
    drift_summary = check_drift(ref_features, cur_features)

    return {
        "predictions_logged": inserted,
        "drift_detected": drift_summary["drift_detected"],
        "drifted_features": drift_summary["drifted_features"],
        "html_report": drift_summary["html_report"],
    }


if __name__ == "__main__":
    result = batch_inference_flow()
    print(result)
