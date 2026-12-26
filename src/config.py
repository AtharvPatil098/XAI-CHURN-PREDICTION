"""Centralized configuration loaded from environment variables / .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
MLARTIFACTS_DIR = ROOT_DIR / "mlartifacts"


class Settings(BaseSettings):
    """Application and MLOps settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = ""
    prefect_api_key: str = ""
    prefect_api_url: str = ""
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "kkbox-churn-xai"


settings = Settings()
