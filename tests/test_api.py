"""Tests for FastAPI /health and /predict endpoints with real SHAP driver extraction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import CustomerFeatures, create_app
from src.features import get_transformed_feature_names
from src.train import build_lgbm_pipeline


def _build_in_memory_artifact() -> dict[str, Any]:
    """Train a tiny deterministic LightGBM pipeline in memory for fast offline API testing."""
    rng = np.random.default_rng(42)
    rows = []
    labels = []
    for i in range(60):
        is_high_risk = i % 2 == 0
        tenure = int(rng.integers(1, 8)) if is_high_risk else int(rng.integers(36, 70))
        monthly = float(rng.uniform(80, 110)) if is_high_risk else float(rng.uniform(35, 65))
        rows.append(
            {
                "gender": "Female" if i % 3 == 0 else "Male",
                "SeniorCitizen": 1 if is_high_risk else 0,
                "Partner": "No" if is_high_risk else "Yes",
                "Dependents": "No" if is_high_risk else "Yes",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if is_high_risk else "DSL",
                "OnlineSecurity": "No" if is_high_risk else "Yes",
                "OnlineBackup": "No" if is_high_risk else "Yes",
                "DeviceProtection": "No" if is_high_risk else "Yes",
                "TechSupport": "No" if is_high_risk else "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month" if is_high_risk else "Two year",
                "PaperlessBilling": "Yes" if is_high_risk else "No",
                "PaymentMethod": (
                    "Electronic check" if is_high_risk else "Credit card (automatic)"
                ),
                "MonthlyCharges": round(monthly, 2),
                "TotalCharges": round(tenure * monthly, 2),
            }
        )
        labels.append(1 if is_high_risk else 0)

    X = pd.DataFrame(rows)
    y = pd.Series(labels)

    pipeline = build_lgbm_pipeline()
    pipeline.fit(X, y)
    feature_names = get_transformed_feature_names(pipeline.named_steps["preprocessor"])

    return {
        "model_version": "0.1.0-test",
        "model_name": "LightGBMClassifier",
        "pipeline": pipeline,
        "feature_names": feature_names,
        "optimal_threshold": 0.30,
        "business_assumptions": {
            "ltv_usd": 500.0,
            "offer_cost_usd": 50.0,
            "acceptance_rate": 0.40,
        },
    }


def test_health_endpoint_reports_loaded_model() -> None:
    app = create_app(artifact=_build_in_memory_artifact())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "0.1.0-test"
    assert body["optimal_threshold"] == 0.30


def test_predict_endpoint_returns_valid_schema_and_top3_shap_drivers() -> None:
    app = create_app(artifact=_build_in_memory_artifact())
    sample_customer = CustomerFeatures(
        tenure=2,
        Contract="Month-to-month",
        InternetService="Fiber optic",
        MonthlyCharges=95.0,
        TotalCharges=190.0,
    )
    with TestClient(app) as client:
        resp = client.post("/predict", json=sample_customer.model_dump())

    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_tier"] in {"Low", "Medium", "High"}
    assert data["recommended_action"] in {"Offer Discount", "No Action"}
    assert isinstance(data["expected_net_value"], float)
    assert len(data["top_risk_factors"]) == 3
    for factor in data["top_risk_factors"]:
        assert factor["impact"] in {"Increases churn risk", "Reduces churn risk"}

    # Invalid negative tenure should fail Pydantic schema validation with 422
    with TestClient(app) as client:
        bad_resp = client.post("/predict", json={"tenure": -5})
    assert bad_resp.status_code == 422
