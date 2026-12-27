"""SHAP explainability helpers for LightGBM churn models."""

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")


def compute_top_k_shap(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
    top_k: int = 3,
) -> list[list[dict[str, Any]]]:
    """Return top-k SHAP feature drivers for each row in X."""
    shap_values = explainer.shap_values(X)
    # For binary classification, LightGBM TreeExplainer may return [neg_class, pos_class]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    results: list[list[dict[str, Any]]] = []
    feature_names = list(X.columns)

    for row_vals in shap_values:
        abs_idx = np.argsort(np.abs(row_vals))[::-1][:top_k]
        drivers = [
            {
                "feature": feature_names[i],
                "shap_value": round(float(row_vals[i]), 4),
                "direction": "increases_churn" if row_vals[i] > 0 else "decreases_churn",
            }
            for i in abs_idx
        ]
        results.append(drivers)
    return results


def save_shap_summary_plot(
    explainer: shap.TreeExplainer,
    X_sample: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate and save a SHAP summary bar plot for MLflow artifact logging."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
