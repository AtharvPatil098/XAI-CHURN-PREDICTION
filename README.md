# ⚡ ChurnIQ — Explainable AI Customer Churn Prediction System

> A production-grade machine learning system that predicts customer churn and explains *why* using SHAP — built with FastAPI, Streamlit, PostgreSQL, XGBoost, and Docker.

---

## 📌 Project Overview

ChurnIQ helps telecom companies identify customers at risk of churning **before it happens** — and explains the AI's reasoning in plain terms so business teams can act on it.

**What it does:**
- 🤖 Predicts churn probability using XGBoost / Random Forest / Logistic Regression
- 🧠 Explains predictions with SHAP (SHapley Additive exPlanations)
- 📊 Shows top risk factors driving the prediction
- 🗄️ Stores all predictions in PostgreSQL for analytics
- 🌐 REST API (FastAPI) + Dashboard (Streamlit)
- 🐳 Fully Dockerized — runs with one command

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                    │
│         Customer Form  │  Prediction  │  Analytics       │
└──────────────────────────┬──────────────────────────────┘
                           │ HTTP REST
┌──────────────────────────▼──────────────────────────────┐
│                    FastAPI Backend                       │
│     /predict  │  /train  │  /health  │  /stats          │
│                   Service Layer                         │
│         PredictionService  │  ModelLoader               │
└──────────────────────────┬──────────────────────────────┘
                           │
        ┌──────────────────┴────────────────────┐
        │                                       │
┌───────▼────────┐                    ┌─────────▼────────┐
│   ML Pipeline  │                    │   PostgreSQL DB  │
│  XGBoost Model │                    │  predictions     │
│  Preprocessor  │                    │  table           │
│  SHAP Explainer│                    └──────────────────┘
└────────────────┘
```

---

## 📁 Folder Structure

```
churn-prediction/
├── backend/
│   ├── api/
│   │   ├── routes/         # FastAPI route handlers
│   │   └── schemas/        # Pydantic request/response models
│   ├── core/
│   │   ├── config.py       # Settings from env vars
│   │   └── logging.py      # Centralized logging
│   ├── db/
│   │   ├── database.py     # SQLAlchemy engine & session
│   │   ├── models/         # ORM models
│   │   └── repositories/   # Data access layer
│   ├── ml/
│   │   ├── training/       # Preprocessor + Trainer
│   │   └── inference/      # ModelLoader + SHAP Explainer
│   └── services/           # Business logic (PredictionService)
├── frontend/
│   └── app.py              # Streamlit dashboard
├── notebooks/              # Jupyter notebooks for EDA & experiments
├── scripts/
│   └── train_model.py      # CLI training script
├── data/                   # Dataset (not committed)
├── models/                 # Saved model artifacts (not committed)
├── logs/                   # Application logs
├── main.py                 # FastAPI entry point
├── requirements.txt
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
└── .env.example
```

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# 1. Clone the repo
git clone <repo-url>
cd churn-prediction

# 2. Set up environment
cp .env.example .env
# Edit .env if needed

# 3. Add the dataset
# Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Place at: data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 4. Start all services
docker-compose up --build

# 5. Train the model (first time)
curl -X POST "http://localhost:8000/api/v1/train"
```

**Services:**
- 🌐 Streamlit Dashboard: http://localhost:8501
- ⚡ FastAPI Docs: http://localhost:8000/docs
- 🐘 PostgreSQL: localhost:5432

---

### Option 2: Local Development

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up .env
cp .env.example .env
# Set POSTGRES_HOST=localhost and your DB credentials

# 3. Add dataset to data/

# 4. Train the model
python scripts/train_model.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 5. Start the API
uvicorn main:app --reload

# 6. Start the frontend (new terminal)
cd frontend
streamlit run app.py
```

---

## 🔌 API Reference

### `POST /api/v1/predict`

Predict churn for a single customer.

**Request body:**
```json
{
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
  "total_charges": 958.20
}
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "Will Churn",
  "churn_probability": 0.8342,
  "top_risk_factors": [
    {"feature": "contract_Month-to-month", "impact": 0.412, "value": "1.0"},
    {"feature": "tenure", "impact": -0.389, "value": "12.0"},
    {"feature": "internet_service_Fiber optic", "impact": 0.201, "value": "1.0"}
  ],
  "model_version": "XGBClassifier",
  "timestamp": "2024-01-15T10:30:00Z",
  "record_id": 42
}
```

### `GET /api/v1/health`
Check API, model, and database status.

### `POST /api/v1/train`
Trigger model retraining.

### `GET /api/v1/stats`
Aggregate churn prediction statistics.

---

## 🧪 Notebooks

| Notebook | Description |
|----------|-------------|
| `01_eda.ipynb` | Exploratory data analysis — distributions, churn patterns |
| `03_model_training.ipynb` | Train all 3 models, compare metrics, ROC curves |
| `05_xai_analysis.ipynb` | SHAP summary plots, waterfall plots, global importance |

---

## 🤖 ML Pipeline

| Step | Details |
|------|---------|
| **Preprocessing** | Median imputation, StandardScaler for numeric; OHE for categorical |
| **Models** | Logistic Regression, Random Forest, XGBoost |
| **Selection** | Best model by ROC-AUC on 20% holdout |
| **Explainability** | SHAP TreeExplainer for tree models, LinearExplainer for LR |
| **Persistence** | joblib for model + sklearn pipeline |

---

## 🔮 Future Improvements

- [ ] Hyperparameter tuning with Optuna
- [ ] MLflow experiment tracking
- [ ] Model drift monitoring
- [ ] Batch prediction endpoint
- [ ] Customer retention recommendation engine
- [ ] A/B testing framework
- [ ] Kubernetes deployment configs
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Real-time streaming with Kafka

---

## 📸 Screenshots

*(Add screenshots of the Streamlit dashboard here)*

- `docs/screenshots/prediction.png`
- `docs/screenshots/analytics.png`
- `docs/screenshots/shap_explanation.png`

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | XGBoost, Scikit-learn, SHAP |
| API | FastAPI + Pydantic |
| Frontend | Streamlit + Plotly |
| Database | PostgreSQL + SQLAlchemy |
| Deployment | Docker + docker-compose |
| Language | Python 3.11 |
