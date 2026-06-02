"""
ml/inference/explainer.py
--------------------------
SHAP-based explainability for individual predictions.
Supports TreeExplainer (XGBoost/RandomForest) and LinearExplainer (LogisticRegression).
"""

import numpy as np
import shap
from loguru import logger
from typing import List, Dict, Any
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ChurnExplainer:
    """
    Wraps SHAP to provide human-readable explanations for churn predictions.

    Uses:
    - TreeExplainer for XGBoost and RandomForest
    - LinearExplainer for Logistic Regression
    """

    def __init__(self, model: Any, feature_names: List[str]):
        """
        Initialize the explainer with a trained model.

        Args:
            model: A trained sklearn/xgboost model
            feature_names: List of feature names (post-preprocessing)
        """
        self.model = model
        self.feature_names = feature_names
        self.explainer = self._build_explainer()
        logger.info(f"SHAP explainer initialized for {type(model).__name__}")

    def _build_explainer(self) -> Any:
        """
        Select the appropriate SHAP explainer based on model type.

        Returns:
            A SHAP explainer object
        """
        if isinstance(self.model, (XGBClassifier, RandomForestClassifier)):
            # TreeExplainer is optimized for tree-based models
            return shap.TreeExplainer(self.model)
        elif isinstance(self.model, LogisticRegression):
            # LinearExplainer for linear models
            return shap.LinearExplainer(self.model, np.zeros((1, len(self.feature_names))))
        else:
            # KernelExplainer as fallback (slower but universal)
            logger.warning(f"Using KernelExplainer for {type(self.model).__name__} — may be slow")
            return shap.KernelExplainer(self.model.predict_proba, np.zeros((1, len(self.feature_names))))

    def explain(self, X: np.ndarray, top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Generate SHAP-based explanation for a single prediction.

        Args:
            X: Preprocessed input array, shape (1, n_features)
            top_n: Number of top risk factors to return

        Returns:
            List of dicts with {feature, impact, value}
            sorted by absolute SHAP value descending
        """
        try:
            shap_values = self.explainer.shap_values(X)

            # For binary classifiers, shap_values may be a list [class0, class1]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use class 1 (churn) values

            # shap_values shape: (1, n_features) → flatten to (n_features,)
            shap_row = shap_values[0]

            # Build list of (feature_name, shap_value, raw_value)
            explanation = []
            for i, (name, impact) in enumerate(zip(self.feature_names, shap_row)):
                explanation.append({
                    "feature": name,
                    "impact": float(impact),
                    "value": str(float(X[0, i])) if i < X.shape[1] else "N/A",
                })

            # Sort by absolute impact, take top N
            explanation.sort(key=lambda x: abs(x["impact"]), reverse=True)
            top_factors = explanation[:top_n]

            logger.debug(f"Top {top_n} risk factors: {[f['feature'] for f in top_factors]}")
            return top_factors

        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            # Return empty explanation rather than crashing
            return []

    def get_global_importance(self, X_sample: np.ndarray, top_n: int = 10) -> List[Dict]:
        """
        Compute mean absolute SHAP values across a sample — global feature importance.

        Args:
            X_sample: Array of multiple samples, shape (n_samples, n_features)
            top_n: Number of top features to return

        Returns:
            List of {feature, mean_abs_shap} sorted by importance
        """
        shap_values = self.explainer.shap_values(X_sample)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        mean_abs = np.abs(shap_values).mean(axis=0)

        importance = [
            {"feature": name, "mean_abs_shap": float(val)}
            for name, val in zip(self.feature_names, mean_abs)
        ]
        importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
        return importance[:top_n]
