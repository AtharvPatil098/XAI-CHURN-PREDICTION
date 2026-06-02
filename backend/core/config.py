"""
core/config.py
--------------
Central configuration using Pydantic Settings.
Reads from environment variables / .env file.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- API ---
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    SECRET_KEY: str = "changeme"
    DEBUG: bool = True
    APP_NAME: str = "Churn Prediction API"
    APP_VERSION: str = "1.0.0"

    # --- Database ---
    POSTGRES_USER: str = "churn_user"
    POSTGRES_PASSWORD: str = "churn_password"
    POSTGRES_DB: str = "churn_db"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    # --- Model paths ---
    MODEL_PATH: str = "models/best_model.joblib"
    PIPELINE_PATH: str = "models/preprocessing_pipeline.joblib"

    @property
    def DATABASE_URL(self) -> str:
        """Construct the database connection URL."""
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """
    Return cached settings instance.
    Using lru_cache ensures the settings object is created once and reused.
    """
    return Settings()
