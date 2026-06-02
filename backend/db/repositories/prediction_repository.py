"""
db/repositories/prediction_repository.py
-----------------------------------------
Data access layer for prediction records.
Abstracts all database operations away from business logic.
"""

from sqlalchemy.orm import Session
from typing import List, Optional
from loguru import logger

from backend.db.models.prediction import PredictionRecord


class PredictionRepository:
    """
    Repository for CRUD operations on PredictionRecord.
    Follows the Repository Pattern to decouple DB logic from services.
    """

    def __init__(self, db: Session):
        """
        Initialize with an active SQLAlchemy session.

        Args:
            db: Active database session (injected via FastAPI dependency)
        """
        self.db = db

    def create(
        self,
        customer_id: Optional[str],
        input_features: dict,
        prediction: int,
        churn_probability: float,
        top_risk_factors: list,
        model_version: str = "1.0.0",
    ) -> PredictionRecord:
        """
        Persist a new prediction record to the database.

        Args:
            customer_id: Optional external ID for the customer
            input_features: Raw input feature dictionary
            prediction: Binary prediction (0 or 1)
            churn_probability: Predicted probability of churn
            top_risk_factors: List of contributing features from SHAP
            model_version: Version string of the model used

        Returns:
            The newly created PredictionRecord instance
        """
        record = PredictionRecord(
            customer_id=customer_id,
            input_features=input_features,
            prediction=prediction,
            churn_probability=churn_probability,
            top_risk_factors=top_risk_factors,
            model_version=model_version,
        )

        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)

        logger.info(f"Saved prediction record id={record.id} prediction={prediction}")
        return record

    def get_by_id(self, record_id: int) -> Optional[PredictionRecord]:
        """Fetch a single prediction by its primary key."""
        return self.db.query(PredictionRecord).filter(
            PredictionRecord.id == record_id
        ).first()

    def get_recent(self, limit: int = 50) -> List[PredictionRecord]:
        """Return the most recent predictions, newest first."""
        return (
            self.db.query(PredictionRecord)
            .order_by(PredictionRecord.created_at.desc())
            .limit(limit)
            .all()
        )

    def get_churn_stats(self) -> dict:
        """
        Aggregate churn statistics for the analytics dashboard.

        Returns:
            Dictionary with total, churn count, no-churn count, churn rate
        """
        total = self.db.query(PredictionRecord).count()
        churned = self.db.query(PredictionRecord).filter(
            PredictionRecord.prediction == 1
        ).count()

        return {
            "total_predictions": total,
            "total_churned": churned,
            "total_retained": total - churned,
            "churn_rate": round(churned / total, 4) if total > 0 else 0.0,
        }
