<div align="center">

# RetainAI

**Enterprise Customer Retention Intelligence Platform**

*Predict churn. Explain why. Act in time.*

[**Live Demo**](https://retainai-zjd9ss7uvoztf8egnpxp9c.streamlit.app/) · [Architecture](#architecture) · [API Reference](#fastapi-endpoints) · [Quick Start](#quick-start)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/AashnaTyagi/RetainAi/actions/workflows/tests.yml/badge.svg)](https://github.com/AashnaTyagi/RetainAi/actions/workflows/tests.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](telecom-ai-retention/backend/main.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](telecom-ai-retention/app/Home.py)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?logo=mlflow&logoColor=white)](telecom-ai-retention/src/train.py)
[![DVC](https://img.shields.io/badge/DVC-Pipeline-945DD6?logo=dvc&logoColor=white)](telecom-ai-retention/dvc.yaml)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)](telecom-ai-retention/docker-compose.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://retainai-zjd9ss7uvoztf8egnpxp9c.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](telecom-ai-retention/LICENSE)

</div>

---

RetainAI is a production-ready customer churn prediction and retention intelligence platform. Instead of stopping at a probability score, it **predicts** which customers are likely to churn, **explains** the drivers behind each prediction with SHAP, and converts those drivers into **concrete, prioritized retention actions** — served through both a dark-themed Streamlit dashboard and a validated FastAPI REST service.

## Live Demo

| Component | Platform | Link |
| :--- | :--- | :--- |
| **Streamlit Dashboard** (11 pages: prediction, SHAP explanations, segmentation, batch scoring, PDF reports) | Streamlit Community Cloud | [Open the app](https://retainai-zjd9ss7uvoztf8egnpxp9c.streamlit.app/) |
| **FastAPI Backend** (REST API with Swagger docs at `/docs`) | Render (Docker, free tier) | Deployed from [`render.yaml`](render.yaml) |

> The Render free tier spins down after inactivity, so the first API request after an idle period can take up to a minute.

---

## At a Glance

| Churn Rate | Monthly Revenue Lost | Top-Decile Lift | Models Benchmarked | Engineered Features | Automated Tests |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **26.5%** | **$139,131** | **2.95x** | **10** | **14** | **106 passing** |

*(1,869 of 7,043 customers churn monthly — ~$1.67M annualized. Targeting the model's top-risk decile captures ~29% of churners, representing ~$41K/month in addressable revenue.)*

---

## Key Capabilities

| Area | What's Built |
| :--- | :--- |
| **Modeling & Imbalance** | 10-model benchmark (Gradient Boosting, CatBoost, Logistic Regression, Random Forest, LightGBM, Voting, Stacking, XGBoost, Extra Trees, Decision Tree); compared SMOTE, ADASYN, and class weighting — ADASYN + Gradient Boosting won on F1. |
| **Feature Engineering** | 14 domain features (CLV, spend intensity, contract risk, service adoption, tenure/revenue segments) with fixed training-time quantile edges and `HighValueCustomer` cutoff persisted on `ChurnPreprocessor` to prevent train/serve skew. |
| **Explainable AI** | Global and per-customer SHAP waterfall plots, LIME cross-checks, and permutation importance. |
| **Retention Engine** | Maps individual SHAP risk drivers to prioritized, deduplicated retention playbooks (`Urgent`, `High`, `Monitor`). |
| **Serving Layer** | FastAPI backend with Pydantic validation, single prediction, JSON batch, and **bulk CSV upload** (`/predict_batch_csv`); modern dark-themed Streamlit app (`Home` + 10 pages) with executive **PDF reports**. |
| **MLOps & CI/CD** | DVC-versioned pipeline, MLflow experiment tracking + gated `production` alias promotion, multi-stage self-training Docker builds, GitHub Actions CI running training + 106 tests + 11-page Streamlit smoke checks on every push. |

---

## Architecture

```mermaid
flowchart LR
    subgraph Research
        NB["notebooks/Analysis.ipynb<br/>Validated Research Pipeline"]
    end

    subgraph SharedCore["Shared Core (src/)"]
        FE["feature_engineering.py<br/>14 Domain Features"]
        PP["preprocessing.py<br/>Encoders · Scaler · Cutoffs"]
        TR["train.py<br/>ADASYN + Gradient Boosting"]
        BA["batch.py & reports.py<br/>Bulk Scoring · PDF"]
        RE["recommendations.py<br/>Action Playbooks"]
    end

    subgraph Serving
        APP["Streamlit Dashboard<br/>Home + 10 Pages"]
        API["FastAPI Backend<br/>7 REST Endpoints"]
    end

    subgraph MLOps
        MLF[("MLflow Registry<br/>SQLite-backed")]
        DVC["DVC Pipeline<br/>dvc.yaml + dvc.lock"]
    end

    NB -. validated methodology .-> FE
    FE --> PP --> TR
    TR --> MLF
    DVC --> TR
    TR --> APP
    TR --> API
    BA --> APP
    BA --> API
    RE --> APP
    RE --> API
```

`src/` is the **single source of truth** across training, batch scoring, the FastAPI service, and the Streamlit dashboard — preventing logic drift between offline experimentation and live inference.

---

## Model Results

### Offline Benchmark (`notebooks/Analysis.ipynb` — Phase 4)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting ⭐** | 0.780 | 0.560 | 0.791 | **0.656** | 0.855 |
| CatBoost | 0.795 | 0.595 | 0.705 | 0.645 | 0.851 |
| Logistic Regression | 0.781 | 0.567 | 0.727 | 0.637 | 0.851 |
| Random Forest | 0.778 | 0.571 | 0.643 | 0.605 | 0.835 |
| LightGBM | 0.776 | 0.570 | 0.619 | 0.594 | 0.835 |
| Voting Classifier | 0.781 | 0.583 | 0.603 | 0.593 | 0.836 |
| Stacking Classifier | 0.781 | 0.586 | 0.587 | 0.586 | 0.838 |
| XGBoost | 0.778 | 0.581 | 0.579 | 0.580 | 0.818 |
| Extra Trees | 0.771 | 0.571 | 0.547 | 0.559 | 0.812 |
| Decision Tree | 0.708 | 0.458 | 0.560 | 0.504 | 0.662 |

> **Honest tuning note:** `RandomizedSearchCV` and `GridSearchCV` tuning on Random Forest, XGBoost, LightGBM, and CatBoost did **not** beat untuned Gradient Boosting (best tuned: XGBoost F1 `0.653` vs. `0.656`). This negative result is preserved in the notebook and `models/model_comparison.json`.

### Reproducible Production Run (`src/train.py`)

| Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :---: | :---: | :---: | :---: | :---: |
| **0.755** | **0.527** | **0.749** | **0.619** | **0.836** |

*(Trained on a fresh stratified split via `python -m src.train --no-promote`; tracked in MLflow and locked in `dvc.lock`.)*

---

## FastAPI Endpoints

Interactive Swagger docs are available at `/docs` once the backend is running.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness & model-readiness check |
| `GET` | `/model_info` | Active model type, feature list, and training strategy |
| `GET` | `/metrics` | Held-out test metrics from the production run |
| `POST` | `/predict` | Single-customer churn probability, label, and priority |
| `POST` | `/predict_batch` | JSON batch scoring (up to 500 customers) |
| `POST` | `/predict_batch_csv` | Bulk CSV upload returning business summary + scored items |
| `POST` | `/explain` | Per-customer SHAP contributions + grounded retention actions |

---

## Quick Start

### Local Development

```bash
git clone https://github.com/AashnaTyagi/RetainAi.git
cd RetainAi/telecom-ai-retention

python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python -m src.train          # trains model & writes artifacts to models/
```

Run the API and dashboard in two terminals:

```bash
# Terminal 1 — FastAPI backend (http://localhost:8000/docs)
uvicorn backend.main:app --reload

# Terminal 2 — Streamlit dashboard (http://localhost:8501)
streamlit run app/Home.py
```

### Docker Compose

Each image is a self-contained multi-stage build that trains its own model at build time:

```bash
cd telecom-ai-retention
docker compose up --build
```

---

## Testing & CI

```bash
cd telecom-ai-retention
pytest --cov=src --cov=backend --cov-report=term-missing
```

- **106 automated tests** covering unit logic, data validation, model quality, batch scoring, PDF report generation, and FastAPI endpoints.
- **Coverage:** `100%` on `src/feature_engineering.py`, `src/preprocessing.py`, `src/recommendations.py`, `src/batch.py`, and `backend/schemas.py`; `99%` on `src/reports.py`; `87%` on `backend/main.py`.
- **GitHub Actions** ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) trains the model, runs the full test suite, and verifies all 11 Streamlit pages load on every push and pull request to `main`.

---

## Deployment

Deployment configs are included for **5 cloud platforms** under [`telecom-ai-retention/deploy/`](telecom-ai-retention/deploy/DEPLOYMENT.md):

- **Streamlit Community Cloud** — dashboard, live at [retainai-zjd9ss7uvoztf8egnpxp9c.streamlit.app](https://retainai-zjd9ss7uvoztf8egnpxp9c.streamlit.app/) (entry point `telecom-ai-retention/app/Home.py`; dependencies resolved from the root [`requirements.txt`](requirements.txt))
- **Render** — FastAPI backend, deployed from the root [`render.yaml`](render.yaml) Blueprint (Docker build; the model is trained at image build time)
- **Railway** — `deploy/railway-backend.json`, `deploy/railway-frontend.json`
- **AWS App Runner** — `deploy/aws/`
- **Azure Container Apps** — `deploy/azure/deploy.sh`
- **GCP Cloud Run** — `deploy/gcp/`

> **Model compatibility:** the committed `models/*.pkl` artifacts were serialized with `scikit-learn==1.9.0`, which is pinned for the dashboard deployment. Docker builds retrain the model, so they are unaffected; after changing the scikit-learn version locally, re-run `python -m src.train`.

---

## Project Structure

```text
RetainAi/
├── .github/workflows/tests.yml      # GitHub Actions CI (train + pytest + Streamlit checks)
├── render.yaml                      # Render Blueprint (FastAPI backend)
├── requirements.txt                 # Streamlit Cloud dependency entry point
├── README.md
└── telecom-ai-retention/
    ├── .streamlit/config.toml       # Dark SaaS theme + custom grouped sidebar nav
    ├── app/                         # Streamlit dashboard (Home + 10 pages + ui.py theme)
    ├── backend/                     # FastAPI REST API (7 endpoints + Pydantic schemas)
    ├── src/                         # Shared core (features, preprocessing, train, batch, reports, recommendations)
    ├── models/                      # Trained artifacts & offline comparison JSONs
    ├── data/                        # Source Telco dataset (DVC-tracked)
    ├── docker/                      # Multi-stage self-training Dockerfiles
    ├── deploy/                      # Render, Railway, AWS, Azure, GCP configs
    ├── docs/                        # Architecture & API documentation
    ├── notebooks/Analysis.ipynb     # Full validated research pipeline
    ├── tests/                       # 106 pytest tests
    ├── docker-compose.yml
    ├── dvc.yaml & dvc.lock
    └── requirements*.txt
```

---

## Author & License

Built by **Aashna Tyagi** — [GitHub](https://github.com/AashnaTyagi)

Licensed under the [MIT License](telecom-ai-retention/LICENSE).
