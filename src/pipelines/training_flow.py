"""Prefect Cloud flow: data validation -> LightGBM training -> SHAP -> MLflow registration."""

from pathlib import Path

import pandas as pd
from prefect import flow, task

from src.config import DATA_DIR
from src.models.train import train_and_register


@task(name="validate_dataset", retries=2, retry_delay_seconds=5)
def validate_dataset(parquet_path: Path) -> dict[str, int | float]:
    """Basic schema and quality validation before training."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Aggregated Parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    required_cols = {"msno", "is_churn", "tx_count", "active_days"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    stats = {
        "rows": len(df),
        "cols": len(df.columns),
        "churn_rate": round(float(df["is_churn"].mean()), 4),
    }
    print(f"Dataset validated: {stats}")
    return stats


@task(name="train_and_register_model")
def run_training(parquet_path: Path, cutoff_date: str) -> str:
    """Run training, SHAP logging, and MLflow @production registration."""
    return train_and_register(parquet_path=parquet_path, cutoff_date=cutoff_date)


@flow(name="kkbox-churn-training-flow")
def training_flow(
    parquet_path: str | None = None,
    cutoff_date: str = "2017-03-31",
) -> str:
    """End-to-end training & registration flow orchestrated with Prefect."""
    path = (
        Path(parquet_path) if parquet_path else DATA_DIR / "processed" / "kkbox_aggregated.parquet"
    )
    validate_dataset(path)
    run_id = run_training(path, cutoff_date)
    print(f"Training flow completed. MLflow Run ID: {run_id}")
    return run_id


if __name__ == "__main__":
    training_flow()
