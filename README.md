# KKBox Churn Prediction — End-to-End MLOps with SHAP Explainability

A production-style, **\$0, no-card** MLOps portfolio project built on the **KKBox Churn Prediction** dataset (~970K users), inspired by the **DataTalks.Club MLOps Zoomcamp** stack.

It covers automated data aggregation, point-in-time feature engineering (leakage-tested), experiment tracking & model registry, cloud workflow orchestration, real-time API serving with **SHAP** explanations, prediction & drift monitoring, Docker Compose packaging, and GitHub Actions CI.

---

## Architecture

```mermaid
flowchart LR
    A["KKBox CSVs<br/>(DuckDB -> Parquet + DVC)"] --> B["Prefect Cloud Flows<br/>(Validate -> Train -> Score -> Drift)"]
    B --> C["MLflow Server<br/>(Local Artifacts: ./mlartifacts)"]
    C <--> D["Neon Postgres<br/>(MLflow Metadata + Prediction & SHAP Logs)"]
    C --> E["FastAPI Service (Docker)<br/>(/health, /predict + SHAP, /metrics)"]
    B --> F["Drift Reports<br/>(KS + PSI JSON/HTML)"]
    E --> G["Prometheus + Grafana<br/>(Optional Docker Profile)"]
```

---

## Tech Stack (\$0, No Credit Card)

| Layer | Tool |
| :--- | :--- |
| **Data Processing & Versioning** | DuckDB, Parquet, local DVC |
| **Modeling & Explainability** | LightGBM, SHAP, scikit-learn |
| **Experiment Tracking & Registry** | MLflow (self-hosted) + Neon Postgres |
| **Orchestration** | Prefect Cloud |
| **Database Logging** | Neon Postgres (`prediction_logs` with `JSONB` SHAP drivers) |
| **API Serving** | FastAPI, Pydantic, Uvicorn |
| **Monitoring & Drift** | KS-test / PSI JSON & HTML reports, Prometheus, Grafana |
| **Packaging & CI** | Docker, Docker Compose, GitHub Actions, Ruff, Pytest, Pre-commit |

---

## Model Performance (Baseline LightGBM)

Trained on **776,768** KKBox rows (stratified 80/20 split, `class_weight="balanced"`):

| Metric | Score |
| :--- | :--- |
| **ROC-AUC** | `0.9942` |
| **PR-AUC** | `0.9494` |
| **Log Loss** | `0.0990` |
| **F1 Score** | `0.8558` |

Top global churn drivers from SHAP (`reports/shap_summary.png`): `total_amount_paid`, `days_since_last_tx`, `days_until_expire`, `auto_renew_ratio`, `tenure_days`, and `cancel_ratio`.

---

## Local Service URLs

| Service | URL | Started By |
| :--- | :--- | :--- |
| **FastAPI Landing** | http://localhost:8000 | `uvicorn` or `docker compose up` |
| **Swagger UI (`/predict`)** | http://localhost:8000/docs | `uvicorn` or `docker compose up` |
| **Health Check** | http://localhost:8000/health | `uvicorn` or `docker compose up` |
| **Prometheus Metrics** | http://localhost:8000/metrics | `uvicorn` or `docker compose up` |
| **MLflow UI** | http://localhost:5000 | `scripts\start_mlflow.bat` or `docker compose up` |
| **Prometheus UI** *(optional)* | http://localhost:9090 | `docker compose --profile monitoring up` |
| **Grafana UI** *(optional)* | http://localhost:3000 | `docker compose --profile monitoring up` (`admin`/`admin`) |

---

## Quickstart (Local)

### 1. Environment Setup
```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -e ".[dev]"
```
Copy `.env.example` to `.env` and fill in your **Neon `DATABASE_URL`** and **Prefect Cloud** credentials.

### 2. Preprocess KKBox Data (DuckDB -> Parquet)
Place `train_v2.csv`, `members_v3.csv`, `transactions_v2.csv`, and `user_logs_v2.csv` in `data/`, then run:
```bash
python -m src.data.preprocess
```

### 3. Start MLflow (Backed by Neon Postgres)
```bash
scripts\start_mlflow.bat
```
Open `http://localhost:5000` for the MLflow UI.

### 4. Train, Explain (SHAP) & Register `@production` Model
```bash
python -m src.models.train
```

### 5. Run Prefect Batch Inference, Neon Logging & Drift Check
```bash
prefect cloud login -k <YOUR_PREFECT_API_KEY>
python -m src.pipelines.batch_inference_flow
```
Generates versioned JSON/HTML drift reports in `reports/drift/` and inserts predictions + top-3 SHAP drivers into Neon's `prediction_logs` table.

### 6. Serve the FastAPI API
```bash
uvicorn src.serving.app:app --reload --port 8000
```
* `GET /` — Service overview
* `GET /health` — Model readiness
* `POST /predict?top_k=3` — Churn probability + top-k SHAP reasons
* `GET /metrics` — Prometheus metrics
* `GET /docs` — Interactive Swagger UI

### 7. Run with Docker Compose
```bash
# MLflow + FastAPI
docker compose up --build

# Include local Prometheus (:9090) + Grafana (:3000)
docker compose --profile monitoring up --build
```

---

## Testing & Linting
```bash
ruff check src tests
pytest
```

---

## Project Structure

```text
XAi-churn-prediction/
├── .github/workflows/ci.yml        # Ruff, pytest, Docker build check
├── monitoring/prometheus.yml       # Local Prometheus scrape config
├── scripts/start_mlflow.bat        # MLflow server launcher (Neon Postgres)
├── src/
│   ├── config.py                   # Pydantic settings from .env
│   ├── data/
│   │   ├── db.py                   # Neon Postgres prediction & SHAP logger
│   │   └── preprocess.py           # DuckDB CSV -> Parquet aggregation
│   ├── features/build_features.py  # Point-in-time feature engineering
│   ├── models/
│   │   ├── explain.py              # SHAP top-k drivers & summary plot
│   │   └── train.py                # LightGBM + MLflow @production registry
│   ├── monitoring/drift.py         # KS-test + PSI JSON/HTML drift reports
│   ├── pipelines/
│   │   ├── training_flow.py        # Prefect training flow
│   │   └── batch_inference_flow.py # Prefect batch scoring & drift flow
│   └── serving/
│       ├── app.py                  # FastAPI (/health, /predict, /metrics)
│       └── schemas.py              # Pydantic request/response models
├── tests/
│   ├── test_api.py                 # FastAPI endpoint tests
│   └── test_features.py            # Feature & data-leakage tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .pre-commit-config.yaml
```
