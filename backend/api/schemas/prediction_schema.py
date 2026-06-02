"""
api/schemas/prediction_schema.py
---------------------------------
Pydantic v2 schemas for request/response validation.
These define the contract between client and API.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
from datetime import datetime


# ─── Request Schema ───────────────────────────────────────────────────────────

class CustomerInput(BaseModel):
    """
    Input schema for a single customer prediction request.
    Mirrors the IBM Telco Churn dataset features.
    """

    # Optional customer identifier for tracking
    customer_id: Optional[str] = Field(None, description="Optional customer identifier")

    # Demographics
    gender: str = Field(..., description="Male or Female")
    senior_citizen: int = Field(..., ge=0, le=1, description="1 if senior citizen, else 0")
    partner: str = Field(..., description="Yes or No")
    dependents: str = Field(..., description="Yes or No")

    # Account info
    tenure: int = Field(..., ge=0, le=100, description="Months with the company")
    contract: str = Field(..., description="Month-to-month, One year, Two year")
    paperless_billing: str = Field(..., description="Yes or No")
    payment_method: str = Field(
        ...,
        description="Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)"
    )

    # Services
    phone_service: str = Field(..., description="Yes or No")
    multiple_lines: str = Field(..., description="Yes, No, or No phone service")
    internet_service: str = Field(..., description="DSL, Fiber optic, or No")
    online_security: str = Field(..., description="Yes, No, or No internet service")
    online_backup: str = Field(..., description="Yes, No, or No internet service")
    device_protection: str = Field(..., description="Yes, No, or No internet service")
    tech_support: str = Field(..., description="Yes, No, or No internet service")
    streaming_tv: str = Field(..., description="Yes, No, or No internet service")
    streaming_movies: str = Field(..., description="Yes, No, or No internet service")

    # Charges
    monthly_charges: float = Field(..., ge=0, description="Monthly charge amount in USD")
    total_charges: float = Field(..., ge=0, description="Total charges over tenure in USD")

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        allowed = {"Male", "Female"}
        if v not in allowed:
            raise ValueError(f"gender must be one of {allowed}")
        return v

    @field_validator("contract")
    @classmethod
    def validate_contract(cls, v: str) -> str:
        allowed = {"Month-to-month", "One year", "Two year"}
        if v not in allowed:
            raise ValueError(f"contract must be one of {allowed}")
        return v

    @field_validator("internet_service")
    @classmethod
    def validate_internet_service(cls, v: str) -> str:
        allowed = {"DSL", "Fiber optic", "No"}
        if v not in allowed:
            raise ValueError(f"internet_service must be one of {allowed}")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "customer_id": "CUST-001",
                "gender": "Male",
                "senior_citizen": 0,
                "partner": "Yes",
                "dependents": "No",
                "tenure": 12,
                "contract": "Month-to-month",
                "paperless_billing": "Yes",
                "payment_method": "Electronic check",
                "phone_service": "Yes",
                "multiple_lines": "No",
                "internet_service": "Fiber optic",
                "online_security": "No",
                "online_backup": "No",
                "device_protection": "No",
                "tech_support": "No",
                "streaming_tv": "Yes",
                "streaming_movies": "Yes",
                "monthly_charges": 79.85,
                "total_charges": 958.20,
            }
        }
    }


# ─── Response Schemas ─────────────────────────────────────────────────────────

class RiskFactor(BaseModel):
    """A single SHAP-derived risk factor."""
    feature: str = Field(..., description="Feature name")
    impact: float = Field(..., description="SHAP value (positive = increases churn risk)")
    value: str = Field(..., description="Customer's actual value for this feature")


class PredictionResponse(BaseModel):
    """Full prediction response returned to the client."""
    prediction: int = Field(..., description="0 = No Churn, 1 = Churn")
    prediction_label: str = Field(..., description="Human-readable label")
    churn_probability: float = Field(..., description="Churn probability (0.0 to 1.0)")
    top_risk_factors: List[RiskFactor] = Field(..., description="Top SHAP features driving the prediction")
    model_version: str = Field(default="1.0.0")
    timestamp: datetime = Field(..., description="UTC prediction timestamp")
    record_id: Optional[int] = Field(None, description="Database record ID for audit")


class HealthResponse(BaseModel):
    """API health check response."""
    status: str
    model_loaded: bool
    database_connected: bool
    version: str


class TrainResponse(BaseModel):
    """Training endpoint response."""
    status: str
    best_model: str
    metrics: dict
    message: str


class StatsResponse(BaseModel):
    """Aggregate prediction statistics."""
    total_predictions: int
    total_churned: int
    total_retained: int
    churn_rate: float
