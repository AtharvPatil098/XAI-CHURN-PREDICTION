"""
ml/training/preprocessor.py
-----------------------------
Data preprocessing pipeline for the Telco Churn dataset.
Handles cleaning, encoding, and scaling in a reproducible way.
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
from loguru import logger
from typing import Tuple
import os


# ─── Feature Definitions ─────────────────────────────────────────────────────

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges"]

BINARY_FEATURES = [
    "gender", "senior_citizen", "partner", "dependents",
    "phone_service", "paperless_billing",
]

CATEGORICAL_FEATURES = [
    "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection", "tech_support",
    "streaming_tv", "streaming_movies", "contract", "payment_method",
]

TARGET_COLUMN = "Churn"


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load the Telco CSV and apply initial cleaning steps.

    Steps:
    - Load CSV
    - Fix TotalCharges (stored as string with spaces)
    - Drop rows with null TotalCharges
    - Convert SeniorCitizen to int (already 0/1)
    - Standardize column names to snake_case

    Args:
        filepath: Path to WA_Fn-UseC_-Telco-Customer-Churn.csv

    Returns:
        Cleaned DataFrame ready for feature engineering
    """
    logger.info(f"Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)

    logger.info(f"Raw dataset shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")

    # Drop customerID — not a predictive feature
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges is sometimes " " for new customers — convert to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total = df["TotalCharges"].isna().sum()
    if missing_total > 0:
        logger.warning(f"Dropping {missing_total} rows with missing TotalCharges")
        df = df.dropna(subset=["TotalCharges"])

    # Standardize column names: Title Case → snake_case
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    # Rename specific columns to match our schema
    rename_map = {
        "seniorcitizen": "senior_citizen",
        "phoneservice": "phone_service",
        "multiplelines": "multiple_lines",
        "internetservice": "internet_service",
        "onlinesecurity": "online_security",
        "onlinebackup": "online_backup",
        "deviceprotection": "device_protection",
        "techsupport": "tech_support",
        "streamingtv": "streaming_tv",
        "streamingmovies": "streaming_movies",
        "paperlessbilling": "paperless_billing",
        "paymentmethod": "payment_method",
        "monthlycharges": "monthly_charges",
        "totalcharges": "total_charges",
    }
    df = df.rename(columns=rename_map)

    # Encode target: Yes → 1, No → 0
    df["churn"] = (df["churn"] == "Yes").astype(int)

    logger.info(f"Cleaned dataset shape: {df.shape}")
    logger.info(f"Churn distribution:\n{df['churn'].value_counts()}")

    return df


def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    Build the sklearn ColumnTransformer preprocessing pipeline.

    Pipeline steps per feature type:
    - Numeric: Impute median → StandardScaler
    - Categorical: Impute mode → OneHotEncoder

    Returns:
        Fitted-ready ColumnTransformer
    """
    # Numeric pipeline: fill missing values, then scale
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline: fill missing, then one-hot encode
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # Combine into a single ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES + BINARY_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """
    Extract final feature names after preprocessing (post-OHE).

    Args:
        preprocessor: A fitted ColumnTransformer

    Returns:
        List of feature name strings
    """
    feature_names = list(NUMERIC_FEATURES)  # Numeric features keep their names

    # Get OHE feature names for categorical + binary features
    cat_encoder = preprocessor.named_transformers_["cat"]["encoder"]
    cat_feature_names = cat_encoder.get_feature_names_out(
        CATEGORICAL_FEATURES + BINARY_FEATURES
    ).tolist()
    feature_names.extend(cat_feature_names)

    return feature_names


def prepare_single_input(customer_data: dict, preprocessor) -> np.ndarray:
    """
    Transform a single customer's raw dict into model-ready features.

    Args:
        customer_data: Dict matching CustomerInput schema
        preprocessor: Fitted ColumnTransformer

    Returns:
        2D numpy array with shape (1, n_features)
    """
    df = pd.DataFrame([customer_data])

    # Ensure all required columns exist
    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
    for col in all_features:
        if col not in df.columns:
            raise ValueError(f"Missing required feature: {col}")

    X = preprocessor.transform(df[all_features])
    return X


def save_pipeline(preprocessor: ColumnTransformer, path: str) -> None:
    """Save the fitted preprocessing pipeline to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(preprocessor, path)
    logger.info(f"Preprocessing pipeline saved to: {path}")


def load_pipeline(path: str) -> ColumnTransformer:
    """Load a previously saved preprocessing pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline not found at: {path}")
    pipeline = joblib.load(path)
    logger.info(f"Preprocessing pipeline loaded from: {path}")
    return pipeline
