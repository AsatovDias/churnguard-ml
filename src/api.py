"""FastAPI inference service for ChurnGuard ML (/health and /predict with SHAP drivers)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import __version__
from src.business import (
    DEFAULT_ACCEPTANCE_RATE,
    DEFAULT_LTV_USD,
    DEFAULT_OFFER_COST_USD,
    assign_risk_tier,
    expected_customer_net_value,
)
from src.train import MODEL_ARTIFACT_PATH, _extract_positive_shap_values

logger = logging.getLogger(__name__)


class CustomerFeatures(BaseModel):
    """Input schema matching the 19 Telco Customer Churn features."""

    gender: Literal["Male", "Female"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(default=6, ge=0, le=120, description="Months the customer has stayed")
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "Yes"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "Yes"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(default=85.0, ge=0.0, le=500.0)
    TotalCharges: float = Field(default=510.0, ge=0.0, le=50000.0)


class RiskFactor(BaseModel):
    """Single customer-level SHAP churn driver."""

    feature: str
    shap_value: float
    impact: Literal["Increases churn risk", "Reduces churn risk"]


class HealthResponse(BaseModel):
    """Health & model readiness payload returned by GET /health."""

    status: str
    model_loaded: bool
    model_version: str
    model_name: str | None = None
    optimal_threshold: float | None = None


class PredictResponse(BaseModel):
    """Prediction response with risk tier, retention action, expected value, and SHAP drivers."""

    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    recommended_action: Literal["Offer Discount", "No Action"]
    expected_net_value: float
    top_risk_factors: list[RiskFactor]
    threshold_used: float
    model_version: str


def format_readable_feature_name(raw_name: str) -> str:
    """Turn one-hot column names like `Contract_Month-to-month` into readable labels."""
    return (
        raw_name.replace("_", " = ", 1) if "_" in raw_name and raw_name[0].isupper() else raw_name
    )


def predict_single_customer(
    customer: CustomerFeatures,
    artifact: dict[str, Any],
    explainer: shap.TreeExplainer,
) -> PredictResponse:
    """Score one customer record and compute top-3 per-customer SHAP drivers."""
    pipeline = artifact["pipeline"]
    feature_names: list[str] = artifact["feature_names"]
    threshold = float(artifact["optimal_threshold"])
    assumptions = artifact.get("business_assumptions", {})
    ltv = float(assumptions.get("ltv_usd", DEFAULT_LTV_USD))
    offer_cost = float(assumptions.get("offer_cost_usd", DEFAULT_OFFER_COST_USD))
    acceptance_rate = float(assumptions.get("acceptance_rate", DEFAULT_ACCEPTANCE_RATE))

    input_df = pd.DataFrame([customer.model_dump()])
    churn_prob = float(pipeline.predict_proba(input_df)[0, 1])

    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = pd.DataFrame(preprocessor.transform(input_df), columns=feature_names)
    shap_row = _extract_positive_shap_values(explainer.shap_values(transformed))[0]

    top_idx = np.argsort(np.abs(shap_row))[::-1][:3]
    top_factors = [
        RiskFactor(
            feature=format_readable_feature_name(feature_names[i]),
            shap_value=round(float(shap_row[i]), 4),
            impact="Increases churn risk" if shap_row[i] >= 0 else "Reduces churn risk",
        )
        for i in top_idx
    ]

    net_value = expected_customer_net_value(
        churn_prob=churn_prob,
        ltv=ltv,
        offer_cost=offer_cost,
        acceptance_rate=acceptance_rate,
    )
    action: Literal["Offer Discount", "No Action"] = (
        "Offer Discount" if churn_prob >= threshold else "No Action"
    )

    return PredictResponse(
        churn_probability=round(churn_prob, 4),
        risk_tier=assign_risk_tier(churn_prob, threshold),  # type: ignore[arg-type]
        recommended_action=action,
        expected_net_value=net_value,
        top_risk_factors=top_factors,
        threshold_used=round(threshold, 2),
        model_version=str(artifact.get("model_version", __version__)),
    )


def create_app(
    artifact: dict[str, Any] | None = None,
    model_path: Path = MODEL_ARTIFACT_PATH,
) -> FastAPI:
    """Create FastAPI app, loading the trained LightGBM artifact + SHAP TreeExplainer."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        loaded = artifact
        if loaded is None and model_path.exists():
            logger.info("Loading model artifact from %s", model_path)
            loaded = joblib.load(model_path)

        application.state.artifact = loaded
        if loaded is not None:
            classifier = loaded["pipeline"].named_steps["classifier"]
            application.state.explainer = shap.TreeExplainer(classifier)
        else:
            application.state.explainer = None
            logger.warning("Model artifact not found at %s. Run `python -m src.train`.", model_path)
        yield

    application = FastAPI(
        title="ChurnGuard ML API",
        description="Customer Churn Prediction, SHAP Explainability & Retention ROI Service.",
        version=__version__,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        """Report API health, model load status, version, and active decision threshold."""
        art = request.app.state.artifact
        return HealthResponse(
            status="ok",
            model_loaded=art is not None,
            model_version=str(art.get("model_version", __version__)) if art else __version__,
            model_name=art.get("model_name") if art else None,
            optimal_threshold=float(art["optimal_threshold"]) if art else None,
        )

    @application.post("/predict", response_model=PredictResponse, tags=["Prediction"])
    def predict(customer: CustomerFeatures, request: Request) -> PredictResponse:
        """Predict churn probability, retention action, expected value, and SHAP drivers."""
        art = request.app.state.artifact
        explainer = request.app.state.explainer
        if art is None or explainer is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifact is not loaded. Run `python -m src.train` first.",
            )
        return predict_single_customer(customer=customer, artifact=art, explainer=explainer)

    return application


app = create_app()
