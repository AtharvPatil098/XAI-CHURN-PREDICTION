"""Point-in-time feature engineering for KKBox churn prediction."""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "city",
    "age_clean",
    "gender_encoded",
    "registered_via",
    "tenure_days",
    "tx_count",
    "total_amount_paid",
    "avg_plan_days",
    "auto_renew_ratio",
    "cancel_ratio",
    "days_since_last_tx",
    "days_until_expire",
    "active_days",
    "avg_secs_per_active_day",
    "completion_ratio",
    "unique_song_ratio",
    "days_since_last_active",
]


def _yyyymmdd_to_days(series: pd.Series, ref_date: str) -> pd.Series:
    """Convert YYYYMMDD integer/float series to days relative to ref_date."""
    dt = pd.to_datetime(series.dropna().astype(int).astype(str), format="%Y%m%d", errors="coerce")
    ref = pd.Timestamp(ref_date)
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[dt.index] = (ref - dt).dt.days
    return result


def build_features(df: pd.DataFrame, cutoff_date: str = "2017-03-31") -> pd.DataFrame:
    """Transform aggregated KKBox data into model-ready features.

    Args:
        df: Aggregated DataFrame from DuckDB preprocessing.
        cutoff_date: Reference date (YYYY-MM-DD) for point-in-time calculations.

    Returns:
        DataFrame with engineered features (and `is_churn` if present).
    """
    out = pd.DataFrame(index=df.index)

    out["city"] = df["city"].fillna(-1).astype(int)
    # Clean unrealistic ages (< 10 or > 90)
    age = df["age"].where((df["age"] >= 10) & (df["age"] <= 90), np.nan)
    out["age_clean"] = age.fillna(age.median() if not age.isna().all() else 25.0)

    gender_map = {"male": 1, "female": 0}
    out["gender_encoded"] = df["gender"].str.lower().map(gender_map).fillna(-1).astype(int)
    out["registered_via"] = df["registered_via"].fillna(-1).astype(int)

    out["tenure_days"] = _yyyymmdd_to_days(df["registration_init_time"], cutoff_date).fillna(0.0)

    tx_count = df["tx_count"].clip(lower=0)
    out["tx_count"] = tx_count
    out["total_amount_paid"] = df["total_amount_paid"].clip(lower=0)
    out["avg_plan_days"] = df["avg_plan_days"].fillna(0.0)
    out["auto_renew_ratio"] = np.where(tx_count > 0, df["auto_renew_count"] / tx_count, 0.0)
    out["cancel_ratio"] = np.where(tx_count > 0, df["cancel_count"] / tx_count, 0.0)

    out["days_since_last_tx"] = _yyyymmdd_to_days(df["last_tx_date"], cutoff_date).fillna(999.0)
    out["days_until_expire"] = -_yyyymmdd_to_days(df["last_expire_date"], cutoff_date).fillna(
        -999.0
    )

    active_days = df["active_days"].clip(lower=0)
    out["active_days"] = active_days
    out["avg_secs_per_active_day"] = np.where(
        active_days > 0, df["total_listening_secs"].clip(lower=0) / active_days, 0.0
    )

    total_songs = (
        df["total_num_25"]
        + df["total_num_50"]
        + df["total_num_75"]
        + df["total_num_985"]
        + df["total_num_100"]
    ).clip(lower=0)
    out["completion_ratio"] = np.where(total_songs > 0, df["total_num_100"] / total_songs, 0.0)
    out["unique_song_ratio"] = np.where(total_songs > 0, df["total_num_unq"] / total_songs, 0.0)
    out["days_since_last_active"] = _yyyymmdd_to_days(df["last_active_date"], cutoff_date).fillna(
        999.0
    )

    if "is_churn" in df.columns:
        out["is_churn"] = df["is_churn"].astype(int)

    return out
