"""Unit and leakage-prevention tests for feature engineering."""

import pandas as pd

from src.features.build_features import FEATURE_COLUMNS, build_features


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "msno": ["u1", "u2"],
            "is_churn": [0, 1],
            "city": [1, None],
            "age": [28, 200],  # 200 is an outlier -> should be cleaned
            "gender": ["male", None],
            "registered_via": [7, 9],
            "registration_init_time": [20150101, 20160601],
            "tx_count": [3, 0],
            "total_amount_paid": [447, 0],
            "avg_plan_days": [30.0, 0.0],
            "auto_renew_count": [3, 0],
            "cancel_count": [0, 0],
            "last_tx_date": [20170315, None],
            "last_expire_date": [20170415, None],
            "active_days": [10, 0],
            "total_num_25": [5, 0],
            "total_num_50": [5, 0],
            "total_num_75": [10, 0],
            "total_num_985": [10, 0],
            "total_num_100": [70, 0],
            "total_num_unq": [80, 0],
            "total_listening_secs": [15000.0, 0.0],
            "last_active_date": [20170330, None],
        }
    )


def test_build_features_columns_and_no_nans() -> None:
    df = _sample_df()
    features = build_features(df, cutoff_date="2017-03-31")

    for col in FEATURE_COLUMNS:
        assert col in features.columns
        assert not features[col].isna().any(), f"NaN found in {col}"

    assert features.loc[1, "age_clean"] == 28.0  # outlier replaced by median
    assert features.loc[0, "completion_ratio"] == 0.7


def test_no_target_leakage_in_feature_columns() -> None:
    assert "is_churn" not in FEATURE_COLUMNS
    assert "msno" not in FEATURE_COLUMNS

    df = _sample_df()
    features = build_features(df, cutoff_date="2017-03-31")
    # Transactions/activity before cutoff_date must have non-negative days_since
    assert (features["days_since_last_tx"] >= 0).all()
    assert (features["days_since_last_active"] >= 0).all()
