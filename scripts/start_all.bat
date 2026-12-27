@echo off
echo Starting full MLOps stack (MLflow + FastAPI + Prometheus + Grafana)...
docker compose --profile monitoring up --build -d
if errorlevel 1 (
    echo.
    echo ERROR: Failed to start Docker Compose. Make sure Docker Desktop is running.
    exit /b 1
)

echo.
echo =========================================================
echo   KKBox Churn MLOps Stack is Running!
echo =========================================================
echo   FastAPI Landing   : http://localhost:8000
echo   Swagger UI / API  : http://localhost:8000/docs
echo   Health Check      : http://localhost:8000/health
echo   Raw Metrics       : http://localhost:8000/metrics
echo   MLflow UI         : http://localhost:5000
echo   Prometheus UI     : http://localhost:9090
echo   Grafana UI        : http://localhost:3000  (admin / admin)
echo =========================================================
echo   To stop everything cleanly, run:
echo     docker compose --profile monitoring down
echo =========================================================
