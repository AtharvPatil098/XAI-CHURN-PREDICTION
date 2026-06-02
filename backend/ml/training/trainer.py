"""
ml/training/trainer.py
------------------------
Model training pipeline: trains Logistic Regression, Random Forest, and XGBoost,
compares them, selects the best, and saves the winner.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from loguru import logger
from typing import Dict, Tuple, Any

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from xgboost import XGBClassifier

from backend.ml.training.preprocessor import (
    load_and_clean_data,
    build_preprocessing_pipeline,
    save_pipeline,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
)


# ─── Model Definitions ───────────────────────────────────────────────────────

def get_models() -> Dict[str, Any]:
    """
    Return a dictionary of models to train and compare.
    All models use fixed random states for reproducibility.
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
    }


# ─── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    Compute classification metrics for a trained model.

    Returns:
        Dict with accuracy, precision, recall, f1, roc_auc
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    return metrics


# ─── Main Training Function ──────────────────────────────────────────────────

def train_pipeline(
    data_path: str,
    model_dir: str = "models",
) -> Dict[str, Any]:
    """
    Full training pipeline:
    1. Load & clean data
    2. Build & fit preprocessing pipeline
    3. Train all models
    4. Evaluate and compare
    5. Select best by ROC-AUC
    6. Save best model + pipeline

    Args:
        data_path: Path to the Telco CSV file
        model_dir: Directory to save trained artifacts

    Returns:
        Dict with best model name, all metrics, and the best model object
    """
    logger.info("=" * 60)
    logger.info("Starting training pipeline")
    logger.info("=" * 60)

    # ── Step 1: Load data ────────────────────────────────────────
    df = load_and_clean_data(data_path)

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
    X = df[all_features]
    y = df["churn"]

    logger.info(f"Features: {len(all_features)} | Samples: {len(df)}")
    logger.info(f"Churn rate: {y.mean():.2%}")

    # ── Step 2: Train/test split ─────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # ── Step 3: Fit preprocessing pipeline ──────────────────────
    preprocessor = build_preprocessing_pipeline()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    logger.info(f"Processed feature shape: {X_train_processed.shape}")

    # ── Step 4: Train all models ─────────────────────────────────
    models = get_models()
    all_metrics: Dict[str, Dict] = {}
    trained_models: Dict[str, Any] = {}

    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train_processed, y_train)
        metrics = evaluate_model(model, X_test_processed, y_test)
        all_metrics[name] = metrics
        trained_models[name] = model

        logger.info(
            f"  {name}: Accuracy={metrics['accuracy']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}"
        )

    # ── Step 5: Select best model by ROC-AUC ────────────────────
    best_model_name = max(all_metrics, key=lambda k: all_metrics[k]["roc_auc"])
    best_model = trained_models[best_model_name]
    best_metrics = all_metrics[best_model_name]

    logger.info("=" * 60)
    logger.info(f"Best model: {best_model_name}")
    logger.info(f"Best metrics: {best_metrics}")
    logger.info("=" * 60)

    # ── Step 6: Save artifacts ───────────────────────────────────
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "best_model.joblib")
    pipeline_path = os.path.join(model_dir, "preprocessing_pipeline.joblib")
    metrics_path = os.path.join(model_dir, "training_metrics.json")

    joblib.dump(best_model, model_path)
    logger.info(f"Best model saved to: {model_path}")

    save_pipeline(preprocessor, pipeline_path)

    with open(metrics_path, "w") as f:
        json.dump({
            "best_model": best_model_name,
            "all_metrics": all_metrics,
            "best_metrics": best_metrics,
        }, f, indent=2)
    logger.info(f"Metrics saved to: {metrics_path}")

    return {
        "best_model": best_model_name,
        "best_metrics": best_metrics,
        "all_metrics": all_metrics,
        "model": best_model,
        "preprocessor": preprocessor,
    }
