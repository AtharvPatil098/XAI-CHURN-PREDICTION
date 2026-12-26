"""Pydantic schemas for the FastAPI churn prediction service."""

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input feature payload matching src.features.build_features.FEATURE_COLUMNS."""

    city: int = Field(default=1, description="Customer city code (-1 if unknown)")
    age_clean: float = Field(default=25.0, ge=0, le=120, description="Cleaned customer age")
    gender_encoded: int = Field(default=1, description="1=male, 0=female, -1=unknown")
    registered_via: int = Field(default=7, description="Registration channel code")
    tenure_days: float = Field(default=365.0, ge=0, description="Days since registration")
    tx_count: int = Field(default=5, ge=0, description="Transaction count before cutoff")
    total_amount_paid: float = Field(default=745.0, ge=0, description="Total amount paid")
    avg_plan_days: float = Field(default=30.0, ge=0, description="Average plan duration in days")
    auto_renew_ratio: float = Field(default=1.0, ge=0.0, le=1.0, description="Auto-renew fraction")
    cancel_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Cancellation fraction")
    days_since_last_tx: float = Field(default=10.0, ge=0, description="Days since last transaction")
    days_until_expire: float = Field(default=20.0, description="Days until membership expires")
    active_days: int = Field(default=15, ge=0, description="Active listening days before cutoff")
    avg_secs_per_active_day: float = Field(
        default=3600.0, ge=0, description="Avg listening seconds per active day"
    )
    completion_ratio: float = Field(default=0.7, ge=0.0, le=1.0, description="Full song ratio")
    unique_song_ratio: float = Field(default=0.8, ge=0.0, le=1.0, description="Unique song ratio")
    days_since_last_active: float = Field(
        default=2.0, ge=0, description="Days since last listening activity"
    )


class ShapDriver(BaseModel):
    """Single top SHAP feature contribution."""

    feature: str
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    """Prediction response with churn probability and top-k SHAP explanations."""

    churn_probability: float
    predicted_churn: int
    model_name: str
    top_shap_drivers: list[ShapDriver]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_name: str
