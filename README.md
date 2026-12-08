# 🛡️ ChurnGuard ML

> **End-to-end Customer Churn Prediction, SHAP Explainability & Retention ROI Service** built on the real IBM Telco Customer Churn dataset (7,043 customers).

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-9cf.svg)](https://lightgbm.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)

---

## Problem Statement

Subscription telecom businesses lose significant recurring revenue when customers cancel unexpectedly—yet sending retention discounts to *everyone* wastes marketing budget on loyal customers who were never going to leave.

**ChurnGuard ML** solves this in two steps:
1. **Predict & Explain Churn Risk:** Trains a leakage-free `scikit-learn` + `LightGBM` pipeline on the IBM Telco dataset and surfaces per-customer **top-3 SHAP risk drivers** (`shap.TreeExplainer`) so retention agents know *why* a customer is at risk.
2. **Optimize Decision Threshold for Net Profit:** Replaces the arbitrary `0.50` classification threshold with a **CV-optimized business threshold** maximizing expected **Net Retention Profit**:
   - Customer Lifetime Value (`LTV`): **$500**
   - Retention Discount Offer Cost: **$50**
   - Offer Acceptance Rate (among true churners): **40%**
   - Theoretical break-even probability: `50 / (500 * 0.40) = 0.25`

---

## Architecture

```mermaid
flowchart LR
    CSV["IBM Telco Churn CSV\n(7,043 rows)"] --> DATA["src/data.py\nValidation & Cleaning"]
    DATA --> FEAT["src/features.py\nDomain Features +\nColumnTransformer"]
    FEAT --> TRAIN["src/train.py\n5-Fold CV:\nLogReg vs. LightGBM"]
    TRAIN --> ROI["src/business.py\nProfit-Optimized\nThreshold Tuning"]
    TRAIN --> ART["models/\nchurn_model.joblib\nmetrics.json"]

    ART --> API["FastAPI Service\nsrc/api.py\n/health & /predict + SHAP"]
    API --> UI["Streamlit Demo\nsrc/app.py\nScorer & Business Impact"]
```

---

## Model Performance (Baseline vs. LightGBM)

Evaluated with **Stratified 5-Fold Cross-Validation** on the 80% training split and evaluated untouched on a **20% stratified holdout test set**:

<!-- METRICS_TABLE_START -->
| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Logistic Regression)** | 0.8449 | 0.8416 | 0.6324 | 0.6149 | 0.5060 | 0.7834 |
| **Main Model (LightGBM)** | **0.8466** | **0.8439** | **0.6619** | **0.6217** | 0.5188 | 0.7754 |
<!-- METRICS_TABLE_END -->

---

## Business ROI Comparison (20% Holdout Test Set)

Decision threshold tuned strictly on **training out-of-fold predictions** (zero test-set leakage) and evaluated on the 20% holdout customers (`LTV = $500`, `Offer Cost = $50`, `Acceptance Rate = 40%`):

<!-- ROI_TABLE_START -->
| Strategy | Threshold | Targeted Customers | True Churners Saved* | Campaign Cost | Net Retention Profit | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| No Model (0% targeted) | — | 0 | 0.0 | $0.00 | **$0.00** | 0.0% |
| Default Threshold (0.50) | 0.50 | 559 | 116.0 | $27,950.00 | **$30,050.00** | 107.5% |
| Profit-Optimized (0.46) | 0.46 | 597 | 122.4 | $29,850.00 | **$31,350.00** | 105.0% |
<!-- ROI_TABLE_END -->

*\*True Churners Saved = True Positives targeted × 40% offer acceptance rate.*

---

## Quickstart

### Local Python 3.11+ Setup
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Download dataset, train Baseline + LightGBM, optimize ROI threshold & export SHAP
python -m src.train --update-readme

# 2. Start the FastAPI inference service
uvicorn src.api:app --host 0.0.0.0 --port 8000

# 3. In a second terminal, launch the 2-tab Streamlit demo
streamlit run src/app.py
```
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Streamlit App:** `http://localhost:8501`

### Docker
```bash
docker build -t churnguard-ml .
docker run -p 8000:8000 churnguard-ml
```

### Example API Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 3,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.5,
    "TotalCharges": 283.5
  }'
```

---

## Testing & Code Quality

```bash
ruff check .
ruff format --check .
pytest -v
```

---

## Repository Structure

```text
churnguard-ml/
├── .github/workflows/ci.yml    # GitHub Actions: Ruff + Pytest
├── models/
│   ├── churn_model.joblib      # Trained LightGBM Pipeline + CV-optimized threshold
│   └── metrics.json            # CV/Test metrics, Profit curve & Global SHAP top-15
├── src/
│   ├── data.py                 # IBM Telco CSV fetcher, validator & cleaner
│   ├── features.py             # Leakage-free domain features + ColumnTransformer
│   ├── business.py             # Retention profit math & threshold optimization
│   ├── train.py                # 5-fold CV training (LogReg vs. LightGBM) + SHAP export
│   ├── api.py                  # FastAPI /health & /predict service with top-3 SHAP drivers
│   └── app.py                  # 2-tab Streamlit demo (Scorer + Business Impact)
├── tests/                      # Pytest suite (data, features, ROI math, FastAPI)
├── Dockerfile                  # Lightweight Python 3.12 container image
├── pyproject.toml              # Project metadata, Ruff & Pytest configuration
└── requirements.txt            # CPU-friendly dependencies
```
