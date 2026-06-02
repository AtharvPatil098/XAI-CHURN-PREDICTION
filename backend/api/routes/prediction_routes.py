"""
api/routes/prediction_routes.py
---------------------------------
FastAPI router for all prediction-related endpoints.
Delegates business logic to the service layer.
"""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from loguru import logger

from backend.db.database import get_db
from backend.services.prediction_service import PredictionService
from backend.db.repositories.prediction_repository import PredictionRepository
from backend.ml.inference.model_loader import model_loader
from backend.api.schemas.prediction_schema import (
    CustomerInput,
    PredictionResponse,
    HealthResponse,
    TrainResponse,
    StatsResponse,
)
from backend.core.config import get_settings

settings = get_settings()
router = APIRouter(prefix="/api/v1", tags=["Predictions"])


# ─── Health Check ─────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """
    Check API health, model status, and database connectivity.
    Use this to verify the system is ready before sending predictions.
    """
    db_ok = False
    try:
        db.execute("SELECT 1")
        db_ok = True
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if model_loader.is_loaded else "degraded",
        model_loaded=model_loader.is_loaded,
        database_connected=db_ok,
        version=settings.APP_VERSION,
    )


# ─── Prediction ───────────────────────────────────────────────────────────────

@router.post("/predict", response_model=PredictionResponse, summary="Predict customer churn")
async def predict_churn(
    customer: CustomerInput,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """
    Predict whether a customer will churn.

    Returns:
    - **prediction**: 0 = No Churn, 1 = Churn
    - **churn_probability**: Confidence score (0.0 to 1.0)
    - **top_risk_factors**: SHAP-based explanations of the top factors
    - **timestamp**: When the prediction was made
    """
    try:
        service = PredictionService(db=db)
        result = service.predict(customer)
        logger.info(
            f"Prediction complete: customer={customer.customer_id} "
            f"prediction={result.prediction} prob={result.churn_probability}"
        )
        return result

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ─── Training ─────────────────────────────────────────────────────────────────

@router.post("/train", response_model=TrainResponse, summary="Retrain the ML model")
async def retrain_model(
    data_path: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
) -> TrainResponse:
    """
    Trigger model retraining from the Telco dataset.

    - Trains Logistic Regression, Random Forest, and XGBoost
    - Selects the best model by ROC-AUC
    - Saves model + pipeline to disk
    - Reloads the model into memory

    **Note**: This is a synchronous operation and may take 1-2 minutes.
    """
    import os
    if not os.path.exists(data_path):
        raise HTTPException(
            status_code=400,
            detail=f"Data file not found at: {data_path}"
        )

    try:
        from backend.ml.training.trainer import train_pipeline

        logger.info("Starting model training via API...")
        result = train_pipeline(data_path=data_path)

        # Reload the model into memory
        model_loader.load()

        return TrainResponse(
            status="success",
            best_model=result["best_model"],
            metrics=result["best_metrics"],
            message=f"Model '{result['best_model']}' trained and loaded successfully.",
        )

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


# ─── Analytics ────────────────────────────────────────────────────────────────

@router.get("/stats", response_model=StatsResponse, summary="Aggregate prediction statistics")
async def get_stats(db: Session = Depends(get_db)) -> StatsResponse:
    """
    Return aggregate churn prediction statistics from the database.
    Used by the analytics dashboard.
    """
    try:
        repo = PredictionRepository(db)
        stats = repo.get_churn_stats()
        return StatsResponse(**stats)
    except Exception as e:
        logger.error(f"Stats query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions/recent", summary="Get recent predictions")
async def get_recent_predictions(
    limit: int = 20,
    db: Session = Depends(get_db),
) -> list:
    """
    Return the most recent N predictions from the database.
    """
    try:
        repo = PredictionRepository(db)
        records = repo.get_recent(limit=limit)
        return [
            {
                "id": r.id,
                "customer_id": r.customer_id,
                "prediction": r.prediction,
                "churn_probability": r.churn_probability,
                "created_at": r.created_at.isoformat(),
            }
            for r in records
        ]
    except Exception as e:
        logger.error(f"Recent predictions query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
