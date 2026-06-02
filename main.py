"""
main.py
--------
FastAPI application entry point.
Registers routers, startup events, and middleware.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.core.config import get_settings
from backend.core.logging import setup_logging
from backend.db.database import create_tables
from backend.ml.inference.model_loader import model_loader
from backend.api.routes.prediction_routes import router as prediction_router

settings = get_settings()

# Create logs directory if it doesn't exist
os.makedirs("logs", exist_ok=True)


# ─── Lifespan (startup/shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handle application startup and shutdown.
    - Initialize logging
    - Create DB tables
    - Load model into memory
    """
    # Startup
    setup_logging()
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Create database tables (no-op if already exist)
    try:
        create_tables()
    except Exception as e:
        logger.warning(f"Could not connect to database on startup: {e}")

    # Load model into memory
    loaded = model_loader.load()
    if loaded:
        logger.info(f"Model ready: {model_loader.model_name}")
    else:
        logger.warning("No trained model found. Use POST /api/v1/train to train first.")

    yield  # Application is running

    # Shutdown
    logger.info("Shutting down Churn Prediction API")


# ─── App Factory ─────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Explainable AI-Powered Customer Churn Prediction System. "
            "Predicts customer churn and explains WHY using SHAP."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS Middleware ────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Register Routers ───────────────────────────────────────────
    app.include_router(prediction_router)

    # ── Root endpoint ──────────────────────────────────────────────
    @app.get("/", tags=["Root"])
    async def root():
        return {
            "app": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "status": "running",
            "docs": "/docs",
        }

    return app


# Create app instance
app = create_app()


# ─── Run directly with uvicorn ────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level="debug" if settings.DEBUG else "info",
    )
