"""Train LightGBM churn model, compute SHAP artifacts, and register in MLflow."""

from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import pandas as pd
import shap
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, REPORTS_DIR, settings
from src.features.build_features import FEATURE_COLUMNS, build_features
from src.models.explain import save_shap_summary_plot

MODEL_NAME = "kkbox-churn-lgbm"


def train_and_register(
    parquet_path: Path | None = None,
    cutoff_date: str = "2017-03-31",
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 6,
) -> str:
    """Train LightGBM on KKBox features, log to MLflow, and promote to @production."""
    if parquet_path is None:
        parquet_path = DATA_DIR / "processed" / "kkbox_aggregated.parquet"

    df_raw = pd.read_parquet(parquet_path)
    df_feat = build_features(df_raw, cutoff_date=cutoff_date)

    X = df_feat[FEATURE_COLUMNS]
    y = df_feat["is_churn"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "num_leaves": 31,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run() as run:
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )

        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)

        metrics = {
            "roc_auc": float(roc_auc_score(y_val, val_probs)),
            "pr_auc": float(average_precision_score(y_val, val_probs)),
            "log_loss": float(log_loss(y_val, val_probs)),
            "f1": float(f1_score(y_val, val_preds)),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # SHAP summary plot artifact
        explainer = shap.TreeExplainer(model)
        sample_size = min(1000, len(X_val))
        shap_plot_path = save_shap_summary_plot(
            explainer,
            X_val.sample(n=sample_size, random_state=42),
            REPORTS_DIR / "shap_summary.png",
        )
        mlflow.log_artifact(str(shap_plot_path), artifact_path="explainability")

        # Log and register model
        mlflow.lightgbm.log_model(
            lgb_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        client = MlflowClient()
        latest_versions = client.get_latest_versions(MODEL_NAME)
        latest_version = max(int(v.version) for v in latest_versions)
        client.set_registered_model_alias(MODEL_NAME, "production", str(latest_version))

        print(f"Run ID: {run.info.run_id}")
        print(f"Metrics: {metrics}")
        print(f"Registered {MODEL_NAME} v{latest_version} with alias @production")
        return run.info.run_id


if __name__ == "__main__":
    train_and_register()
