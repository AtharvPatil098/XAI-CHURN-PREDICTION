"""
services/prediction_service.py
--------------------------------
Business logic layer for making churn predictions.
Orchestrates preprocessing → inference → SHAP → DB storage.
"""

import numpy as np
from datetime import datetime, timezone
from loguru import logger
from typing import Optional
from sqlalchemy.orm import Session

from backend.ml.inference.model_loader import model_loader
from backend.ml.training.preprocessor import (
    prepare_single_input,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
)
from backend.db.repositories.prediction_repository import PredictionRepository
from backend.api.schemas.prediction_schema import (
    CustomerInput, PredictionResponse, RiskFactor
)


class PredictionService:
    """
    Orchestrates the full prediction flow:
    1. Validate & transform input
    2. Run model inference
    3. Generate SHAP explanation
    4. Persist to database
    5. Return structured response
    """

    def __init__(self, db: Optional[Session] = None):
        """
        Args:
            db: Optional database session. If provided, predictions are stored.
        """
        self.db = db

    def predict(self, customer: CustomerInput) -> PredictionResponse:
        """
        Run end-to-end churn prediction for a single customer.

        Args:
            customer: Validated customer input (from Pydantic schema)

        Returns:
            PredictionResponse with prediction, probability, and explanations
        """
        if not model_loader.is_loaded:
            raise RuntimeError("Model is not loaded. Run the training pipeline first.")

        logger.info(f"Running prediction for customer: {customer.customer_id or 'anonymous'}")

        # ── Step 1: Build feature dict ────────────────────────────
        feature_dict = self._build_feature_dict(customer)

        # ── Step 2: Preprocess ────────────────────────────────────
        X = prepare_single_input(feature_dict, model_loader.preprocessor)

        # ── Step 3: Predict ───────────────────────────────────────
        prediction = int(model_loader.model.predict(X)[0])
        churn_proba = float(model_loader.model.predict_proba(X)[0][1])

        logger.info(
            f"Prediction={prediction} | Probability={churn_proba:.4f}"
        )

        # ── Step 4: SHAP Explanation ──────────────────────────────
        raw_factors = []
        if model_loader.explainer:
            raw_factors = model_loader.explainer.explain(X, top_n=5)

        risk_factors = [
            RiskFactor(
                feature=f["feature"],
                impact=f["impact"],
                value=f["value"],
            )
            for f in raw_factors
        ]

        # ── Step 5: Persist to DB ─────────────────────────────────
        record_id = None
        if self.db:
            try:
                repo = PredictionRepository(self.db)
                record = repo.create(
                    customer_id=customer.customer_id,
                    input_features=feature_dict,
                    prediction=prediction,
                    churn_probability=churn_proba,
                    top_risk_factors=[f.model_dump() for f in risk_factors],
                    model_version=model_loader.model_name,
                )
                record_id = record.id
            except Exception as e:
                logger.error(f"Failed to save prediction to DB: {e}")
                # Don't fail the whole request if DB write fails

        # ── Step 6: Build response ────────────────────────────────
        return PredictionResponse(
            prediction=prediction,
            prediction_label="Will Churn" if prediction == 1 else "Will Not Churn",
            churn_probability=round(churn_proba, 4),
            top_risk_factors=risk_factors,
            model_version=model_loader.model_name,
            timestamp=datetime.now(timezone.utc),
            record_id=record_id,
        )

    def _build_feature_dict(self, customer: CustomerInput) -> dict:
        """
        Convert CustomerInput Pydantic model into a flat feature dictionary
        matching the preprocessor's expected column names.
        """
        return {
            "tenure": customer.tenure,
            "monthly_charges": customer.monthly_charges,
            "total_charges": customer.total_charges,
            "gender": customer.gender,
            "senior_citizen": customer.senior_citizen,
            "partner": customer.partner,
            "dependents": customer.dependents,
            "phone_service": customer.phone_service,
            "paperless_billing": customer.paperless_billing,
            "multiple_lines": customer.multiple_lines,
            "internet_service": customer.internet_service,
            "online_security": customer.online_security,
            "online_backup": customer.online_backup,
            "device_protection": customer.device_protection,
            "tech_support": customer.tech_support,
            "streaming_tv": customer.streaming_tv,
            "streaming_movies": customer.streaming_movies,
            "contract": customer.contract,
            "payment_method": customer.payment_method,
        }
