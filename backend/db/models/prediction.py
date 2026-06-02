"""
db/models/prediction.py
-----------------------
SQLAlchemy ORM model for storing churn predictions.
Each prediction record captures the input, result, and timestamp.
"""

from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, JSON, Text
from sqlalchemy.sql import func
from backend.db.database import Base


class PredictionRecord(Base):
    """
    Stores every prediction made via the API.

    Columns:
        id              - Auto-incremented primary key
        customer_id     - Optional external customer identifier
        input_features  - JSON snapshot of the input data
        prediction      - Binary outcome: 1=Churn, 0=No Churn
        churn_probability - Model confidence (0.0 – 1.0)
        top_risk_factors - JSON list of top SHAP-driven risk factors
        model_version   - Which model made this prediction
        created_at      - UTC timestamp of prediction
    """

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_id = Column(String(100), nullable=True, index=True)

    # Raw input features stored as JSON for full auditability
    input_features = Column(JSON, nullable=False)

    # Prediction outputs
    prediction = Column(Integer, nullable=False)          # 0 or 1
    churn_probability = Column(Float, nullable=False)     # 0.0 to 1.0
    top_risk_factors = Column(JSON, nullable=True)        # List of {feature, impact}

    # Metadata
    model_version = Column(String(50), nullable=True, default="1.0.0")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return (
            f"<PredictionRecord id={self.id} "
            f"prediction={self.prediction} "
            f"probability={self.churn_probability:.3f}>"
        )
