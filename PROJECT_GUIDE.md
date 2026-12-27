# KKBox Churn Prediction MLOps — Complete Learning & Reference Guide

This document is your **step-by-step handbook** to understand, run, explain in interviews, and rebuild this entire **\$0, no-credit-card MLOps portfolio project** from scratch.

---

## 1. What This Project Does (Big Picture)

This project predicts **whether a music streaming customer (KKBox) will churn** (stop renewing their subscription), explains **why** each customer is at risk using **SHAP**, tracks every experiment and model version in **MLflow (backed by Neon Postgres)**, orchestrates training and batch scoring via **Prefect Cloud**, monitors **data drift & API latency**, and serves real-time predictions via a **Dockerized FastAPI** service—with **GitHub Actions CI** checking every push.

```mermaid
flowchart LR
    A["KKBox CSVs<br/>(DuckDB -> Parquet + DVC)"] --> B["Prefect Cloud Flows<br/>(Validate -> Train -> Score -> Drift)"]
    B --> C["MLflow Server<br/>(Artifacts: ./mlartifacts)"]
    C <--> D["Neon Postgres<br/>(MLflow Metadata + prediction_logs)"]
    C --> E["FastAPI Service<br/>(/health, /predict + SHAP, /metrics)"]
    B --> F["Drift Reports<br/>(KS + PSI JSON/HTML)"]
    E --> G["Prometheus (:9090)<br/>Scrapes /metrics"]
    G --> H["Grafana (:3000)<br/>Dashboards & Charts"]
```

---

## 2. About the Dataset (KKBox Churn Prediction)

The **KKBox Churn Prediction Challenge** comes from Kaggle and represents **KKBox**, Asia's leading music streaming service (~970K labeled users in `v2`).

### Which 4 Files We Used (and Why)
| File | What It Contains | Role in Project |
| :--- | :--- | :--- |
| **`train_v2.csv`** | `msno` (user ID), `is_churn` (`1` = churned, `0` = renewed) | Target labels (~9% churn → imbalanced binary classification) |
| **`members_v3.csv`** | `city`, `bd` (age), `gender`, `registered_via`, `registration_init_time` | Demographics & tenure |
| **`transactions_v2.csv`** | `payment_plan_days`, `plan_list_price`, `actual_amount_paid`, `is_auto_renew`, `transaction_date`, `membership_expire_date`, `is_cancel` | Subscription & payment signals (strongest churn predictors!) |
| **`user_logs_v2.csv`** | Daily listening counts: `num_25`, `num_50`, `num_75`, `num_985`, `num_100`, `num_unq`, `total_secs`, `date` | Engagement & listening behavior |

> **Why we skipped `user_logs.csv`:** The original `user_logs.csv` is ~30 GB uncompressed, which breaks most laptops and free-tier storage. The `_v2` and `_v3` files give you a realistic, large-scale (~1M-row) dataset without needing paid cloud storage.

### Key ML Concepts Used on This Dataset
* **Imbalanced Classification (~9% positive class):** That is why we evaluate **PR-AUC (`0.9494`)** and **F1 (`0.8558`)** in addition to **ROC-AUC (`0.9942`)**, and use `class_weight="balanced"` in LightGBM.
* **Point-in-Time Cutoff (`cutoff_date = 20170331`):** All transaction and listening aggregations only use events **on or before** `2017-03-31` to prevent **data leakage** (accidentally letting future information leak into training features).
* **Domain Reality (What SHAP Showed Us):** Payment & renewal behavior (`total_amount_paid`, `days_since_last_tx`, `days_until_expire`, `auto_renew_ratio`, `tenure_days`, `cancel_ratio`) drives churn far more than raw listening ratios (`completion_ratio`, `unique_song_ratio`).

---

## 3. Languages, Tools & Scripts Used (and Why)

### Languages
* **Python 3.11** — Core ML, API, pipeline, and test code (`>=3.10,<3.13` because `lightgbm`/`shap`/`evidently` aren't ready for Python 3.14 yet).
* **SQL (via DuckDB & PostgreSQL)** — Fast out-of-core CSV aggregation and Neon Postgres `prediction_logs` table management.
* **YAML** — GitHub Actions CI (`.github/workflows/ci.yml`), Docker Compose (`docker-compose.yml`), Prometheus (`monitoring/prometheus.yml`), and Pre-commit (`.pre-commit-config.yaml`).
* **Dockerfile** — Container blueprint for serving the FastAPI app reproducibly.
* **Windows Batch (`.bat`)** — One-click launchers (`scripts/start_mlflow.bat`, `scripts/start_all.bat`).

### Tools & MLOps Stack (\$0, No-Card Mapping)
| Layer | Tool We Used | What It Replaces (MLOps Zoomcamp) | What It Does in This Project |
| :--- | :--- | :--- | :--- |
| **Data Processing** | **DuckDB** + **Pandas** + **PyArrow** | Raw Pandas / Spark | Aggregates huge CSVs into a fast ZSTD-compressed Parquet file without crashing RAM |
| **Data Versioning** | **DVC** (local remote) | AWS S3 | Tracks version pointers (`*.dvc`) for large Parquet files outside Git |
| **ML Model** | **LightGBM** + **scikit-learn** | XGBoost / sklearn | Fast gradient-boosted trees on ~777K training rows |
| **Explainability (XAI)** | **SHAP** | Black-box predictions | Produces global bar charts (`reports/shap_summary.png`) and per-user top-k churn reasons |
| **Experiment Tracking & Registry** | **MLflow** (local server) | Hosted MLflow / DagsHub | Logs params, metrics, SHAP artifacts, and manages model alias `@production` |
| **Database** | **Neon Postgres** (Free Tier) | AWS RDS Postgres | Stores MLflow metadata **and** batch `prediction_logs` with `JSONB` SHAP explanations |
| **Orchestration** | **Prefect Cloud** (Free Tier) | Self-hosted Prefect | Tracks, retries, and visualizes `training_flow` and `batch_inference_flow` runs |
| **API Serving** | **FastAPI** + **Pydantic** + **Uvicorn** | Flask | Validates requests and serves `/health`, `/predict` (with SHAP), and `/metrics` |
| **Drift Monitoring** | **SciPy KS-test + PSI** | Evidently AI Cloud | Saves standalone JSON & HTML drift reports in `reports/drift/` |
| **Service Monitoring** | **Prometheus** + **Grafana** | Grafana Cloud | Scrapes `/metrics` and visualizes request rate & latency (optional Docker profile) |
| **Containerization** | **Docker** + **Docker Compose** | AWS ECS / EC2 | Packages MLflow, FastAPI, Prometheus, and Grafana so anyone can run locally |
| **Code Quality & Testing** | **Ruff**, **Pre-commit**, **Pytest** | Flake8 / Black / Unittest | Auto-formats/lints code and runs unit, leakage-prevention, and API tests |
| **CI/CD** | **GitHub Actions** | AWS CodePipeline | Runs `ruff`, `pytest`, and `docker build` automatically on every push/PR |

---

## 4. Proper Order to Read the Codebase (Learning Path)

Read the files in **exact data-flow order**—don't start with Docker or CI!

1. **[pyproject.toml](pyproject.toml)** & **[.env.example](.env.example)** — Understand dependencies, Python version pin, Ruff/Pytest settings, and required environment variables.
2. **[src/config.py](src/config.py)** — How settings (`DATABASE_URL`, `MLFLOW_TRACKING_URI`, `PREFECT_API_KEY`) and file paths are loaded cleanly via Pydantic.
3. **[src/data/preprocess.py](src/data/preprocess.py)** — How DuckDB runs SQL directly over the 4 KKBox CSVs with `cutoff_date <= 20170331` and writes `data/processed/kkbox_aggregated.parquet`.
4. **[src/features/build_features.py](src/features/build_features.py)** — How raw aggregates become clean ML features (`age_clean`, `tenure_days`, `auto_renew_ratio`, `cancel_ratio`, `days_since_last_tx`, `days_until_expire`, `completion_ratio`, etc.).
5. **[tests/test_features.py](tests/test_features.py)** — Unit tests and leakage-prevention checks verifying `is_churn`/`msno` are never in `FEATURE_COLUMNS`.
6. **[src/models/explain.py](src/models/explain.py)** — How `shap.TreeExplainer` produces both per-row top-k explanations and the global summary bar plot.
7. **[src/models/train.py](src/models/train.py)** — Stratified train/val split, LightGBM training, metric logging (`roc_auc`, `pr_auc`, `log_loss`, `f1`), SHAP artifact upload, and promoting `kkbox-churn-lgbm` to `@production`.
8. **[src/data/db.py](src/data/db.py)** — How `psycopg` v3 creates `prediction_logs` in Neon Postgres and inserts predictions + `JSONB` SHAP arrays.
9. **[src/monitoring/drift.py](src/monitoring/drift.py)** — How KS-test and Population Stability Index (PSI) detect feature drift and emit HTML/JSON reports.
10. **[src/pipelines/training_flow.py](src/pipelines/training_flow.py)** & **[src/pipelines/batch_inference_flow.py](src/pipelines/batch_inference_flow.py)** — How Prefect wraps steps into `@task` and `@flow` decorators with retries and cloud visibility.
11. **[src/serving/schemas.py](src/serving/schemas.py)** & **[src/serving/app.py](src/serving/app.py)** — FastAPI input validation, model loading on startup (`lifespan`), `/predict` + SHAP, `/health`, and Prometheus `/metrics`.
12. **[tests/test_api.py](tests/test_api.py)** — How to test FastAPI endpoints cleanly with dummy mocks (no live MLflow needed in CI!).
13. **[Dockerfile](Dockerfile)**, **[docker-compose.yml](docker-compose.yml)**, **[monitoring/prometheus.yml](monitoring/prometheus.yml)** — Packaging & local monitoring.
14. **[.github/workflows/ci.yml](.github/workflows/ci.yml)** — Automated CI pipeline on GitHub.

---

## 5. How to Run & Stop Everything

### Option A: VS Code Terminal (CMD) — Best for Development

1. **Activate Python 3.11 venv:**
   ```cmd
   venv\Scripts\activate
   ```
2. **Preprocess raw CSVs -> Parquet (only when data changes):**
   ```cmd
   python -m src.data.preprocess
   ```
3. **Terminal 1 — Start MLflow (backed by Neon Postgres):**
   ```cmd
   scripts\start_mlflow.bat
   ```
4. **Terminal 2 — Train & register `@production` model (optional if already trained):**
   ```cmd
   venv\Scripts\activate
   python -m src.models.train
   ```
5. **Terminal 2 — Run Prefect batch inference, Neon logging & drift check:**
   ```cmd
   python -m src.pipelines.batch_inference_flow
   ```
6. **Terminal 2 — Start FastAPI server:**
   ```cmd
   uvicorn src.serving.app:app --reload --port 8000
   ```
7. **Run lint & tests manually:**
   ```cmd
   ruff check src tests
   pytest
   ```
8. **Stop cleanly:** Press `Ctrl + C` in both terminals and close them. Neon Postgres auto-suspends after inactivity; Prefect Cloud has no background worker running.

### Option B: Docker Compose — Full Stack (Including Prometheus & Grafana)

1. Close any local `start_mlflow.bat` or `uvicorn` terminals (so ports `5000` and `8000` are free).
2. Open **Docker Desktop** and wait for **Engine running**.
3. Start everything with one command:
   ```cmd
   scripts\start_all.bat
   ```
   *(This runs `docker compose --profile monitoring up --build -d` and prints all clickable URLs.)*
4. **Stop everything cleanly:**
   ```cmd
   docker compose --profile monitoring down
   ```
   Then right-click **Docker Desktop** in the Windows system tray → **Quit Docker Desktop**.

---

## 6. Guide to Every Localhost URL & Cloud Dashboard

| URL | What It Is | How to Navigate / What to Do |
| :--- | :--- | :--- |
| **`http://localhost:8000`** | FastAPI Landing | Quick JSON summary listing all API routes. |
| **`http://localhost:8000/docs`** | **Swagger UI** | Scroll to `POST /predict` → click **Try it out** → edit feature values (try `auto_renew_ratio: 0`, `cancel_ratio: 1`) → click **Execute** to see `churn_probability` & `top_shap_drivers`. Also test `GET /health`. |
| **`http://localhost:8000/health`** | Health Check | Should return `{"status": "ok", "model_loaded": true, "model_name": "kkbox-churn-lgbm"}`. |
| **`http://localhost:8000/metrics`** | Raw Prometheus Metrics | Plain-text metrics emitted by `prometheus-fastapi-instrumentator`. This is what Prometheus scrapes. |
| **`http://localhost:5000`** | **MLflow UI** | Click experiment **`kkbox-churn-xai`** → click a run → inspect **Metrics** (`roc_auc`, `pr_auc`, `log_loss`, `f1`), **Parameters**, and **Artifacts → explainability → `shap_summary.png`**. Click **Models** tab → `kkbox-churn-lgbm` → verify alias **`@production`**. |
| **`http://localhost:9090`** | **Prometheus UI** *(Docker)* | Click **Status → Targets** to verify `churn-api` is **`UP`**. You don't need to run jobs here—it scrapes `/metrics` every 15s automatically. |
| **`http://localhost:3000`** | **Grafana UI** *(Docker)* | Log in with `admin` / `admin`. First time: **Connections → Data sources → Add → Prometheus** → URL: **`http://prometheus:9090`** → **Save & test**. Open **Explore** or build a dashboard panel with:<br>• Request rate: `rate(http_requests_total[1m])`<br>• p95 latency: `histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket[5m])) by (le))`<br>Call `POST /predict` a few times in `/docs` and watch the graph move! |
| **Prefect Cloud** | `https://app.prefect.cloud` | Check **Flow Runs** to inspect task states, logs, durations, and retries for `kkbox-batch-inference-flow`. |
| **Neon Console** | `https://console.neon.tech` | Check **Tables → `prediction_logs`** (SQL Editor: `SELECT * FROM prediction_logs LIMIT 10;`) to verify predictions and `top_shap_drivers` JSONB rows are saved. |
| **GitHub Actions** | Repo → **Actions** tab | Confirm every push/PR runs green for `lint-and-test` (`ruff` + `pytest`) and `docker-build`. |

---

## 7. Every Error We Faced & Its Exact Solution

Keeping a log of real debugging wins is gold for interviews:

| # | Error / Symptom | Root Cause | Solution |
| :-: | :--- | :--- | :--- |
| 1 | `ERROR: Package requires Python <3.13,>=3.10` (found `3.14.0`) | Default `.venv` used Python 3.14, unsupported by ML wheels (`lightgbm`, `shap`, `evidently`) | Created a Python 3.11 venv: `py -3.11 -m venv venv` |
| 2 | `PermissionError: [WinError 5] Access is denied: 'C:\Users\athar\.cache\pre-commit'` | Windows restricted access to `C:\Users\athar\.cache` | Set permanently: `setx PRE_COMMIT_HOME "%LOCALAPPDATA%\pre-commit"` |
| 3 | `'New-Item' is not recognized` | Running PowerShell syntax inside Windows `cmd.exe` | Used `mkdir ..\dvc_storage` |
| 4 | `ERROR: bad DVC file name '...parquet.dvc' is git-ignored` | `data/` in `.gitignore` ignored subdirectories, so `!data/**/*.dvc` couldn't un-ignore files inside `data/processed/` | Updated `.gitignore` to un-ignore `data/processed/` and `data/processed/*.dvc` |
| 5 | `The syntax of the command is incorrect` in `start_mlflow.bat` | Invalid Windows batch string slicing (`%%A:~0,1%`) | Replaced batch `.env` parsing with Python `dotenv` + `subprocess.run` |
| 6 | `ModuleNotFoundError: No module named 'psycopg'` | Newer SQLAlchemy/MLflow expects `psycopg` (v3) instead of `psycopg2` | Installed & pinned `psycopg[binary]>=3.2.0` |
| 7 | `failed to resolve host '...neon.tech': [Errno 11001] getaddrinfo failed` / `Query refused` | Reliance Jio router DNS refused lookups for `*.neon.tech` | Confirmed with `nslookup ... 8.8.8.8`, switched Windows DNS to Cloudflare (`1.1.1.1`) / Google (`8.8.8.8`), and used the direct (non-`-pooler`) Neon URL |
| 8 | `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` | `pip` installed `pyarrow 26.0.1`, while `numpy<2.0` is pinned for `shap`/`evidently` | Pinned `pyarrow>=18.0.0,<20.0.0` (installed `19.0.1`) |
| 9 | `pytest` error: `No module named 'backend'` | Stale test files left over from the pre-refactor project structure | Deleted `tests/test_batch_prediction.py` and `tests/test_prediction_service.py` |
| 10 | FastAPI returned `404 Not Found` at `http://127.0.0.1:8000/` | No root `/` route existed (docs are at `/docs`) | Added a friendly `GET /` route returning links to all endpoints |
| 11 | GitHub Actions `pytest` exit code 2: `No module named 'src.models'` | `models/` (no leading slash) in `.gitignore` accidentally ignored `src/models/` too! | Changed `models/` → `/models/` in `.gitignore`, committed & pushed `src/models/` |
| 12 | `failed to connect to the docker API ... dockerDesktopLinuxEngine` | Docker Desktop wasn't started yet | Opened Docker Desktop and waited for **Engine running** |
| 13 | Pre-commit `ruff` / `ruff-format` "Failed" on commit | Hook automatically reformatted files to match project style | Re-ran `git add .` and `git commit` |

---

## 8. Free Learning Resources

### MLOps Curriculum & Fundamentals
* **DataTalks.Club MLOps Zoomcamp (Free Course & GitHub):** https://github.com/DataTalksClub/mlops-zoomcamp
* **Kaggle KKBox Churn Prediction Dataset:** https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge

### Core Tools (Official Docs & Tutorials)
* **DuckDB SQL Guide:** https://duckdb.org/docs/
* **DVC Get Started:** https://dvc.org/doc/start
* **LightGBM Docs:** https://lightgbm.readthedocs.io/
* **SHAP Documentation:** https://shap.readthedocs.io/
* **MLflow Tracking & Model Registry:** https://mlflow.org/docs/latest/
* **Prefect Docs:** https://docs.prefect.io/
* **Neon Postgres Docs:** https://neon.tech/docs/introduction
* **FastAPI Official Tutorial:** https://fastapi.tiangolo.com/tutorial/
* **Docker & Compose Get Started:** https://docs.docker.com/get-started/
* **Prometheus Basics:** https://prometheus.io/docs/introduction/overview/
* **Grafana Tutorials:** https://grafana.com/tutorials/
* **Ruff Linter & Formatter:** https://docs.astral.sh/ruff/
* **Pytest Documentation:** https://docs.pytest.org/
* **GitHub Actions Quickstart:** https://docs.github.com/en/actions/quickstart
