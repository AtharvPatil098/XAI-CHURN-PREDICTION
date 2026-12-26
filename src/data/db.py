"""Neon Postgres helper for logging batch predictions and top-k SHAP explanations."""

import json
from typing import Any

import psycopg

from src.config import settings


def init_predictions_table(database_url: str | None = None) -> None:
    """Create the prediction_logs table in Neon Postgres if it does not exist."""
    db_url = database_url or settings.database_url
    if not db_url:
        raise ValueError("DATABASE_URL is not configured.")

    ddl = """
    CREATE TABLE IF NOT EXISTS prediction_logs (
        id BIGSERIAL PRIMARY KEY,
        run_id TEXT NOT NULL,
        msno TEXT NOT NULL,
        churn_probability DOUBLE PRECISION NOT NULL,
        predicted_churn SMALLINT NOT NULL,
        top_shap_drivers JSONB NOT NULL,
        model_name TEXT NOT NULL,
        created_at TIMESTAMPTZ DEFAULT NOW()
    );
    """
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


def log_predictions_batch(
    records: list[dict[str, Any]],
    database_url: str | None = None,
) -> int:
    """Insert a batch of prediction records (with SHAP JSON) into Neon Postgres.

    Each record should contain:
        run_id, msno, churn_probability, predicted_churn, top_shap_drivers, model_name
    """
    if not records:
        return 0

    db_url = database_url or settings.database_url
    init_predictions_table(db_url)

    insert_sql = """
    INSERT INTO prediction_logs (
        run_id, msno, churn_probability, predicted_churn, top_shap_drivers, model_name
    )
    VALUES (%s, %s, %s, %s, %s::jsonb, %s);
    """
    rows = [
        (
            r["run_id"],
            r["msno"],
            float(r["churn_probability"]),
            int(r["predicted_churn"]),
            json.dumps(r["top_shap_drivers"]),
            r["model_name"],
        )
        for r in records
    ]
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.executemany(insert_sql, rows)
        conn.commit()
    return len(rows)
