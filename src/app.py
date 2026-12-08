"""Streamlit 2-tab interactive demo for ChurnGuard ML: Customer Scorer & Business ROI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import shap
import streamlit as st

from src.api import CustomerFeatures, predict_single_customer
from src.train import METRICS_PATH, MODEL_ARTIFACT_PATH

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


@st.cache_resource
def load_local_model() -> tuple[dict[str, Any] | None, shap.TreeExplainer | None]:
    """Load local joblib artifact as fallback when running Streamlit standalone."""
    if not MODEL_ARTIFACT_PATH.exists():
        return None, None
    artifact = joblib.load(MODEL_ARTIFACT_PATH)
    explainer = shap.TreeExplainer(artifact["pipeline"].named_steps["classifier"])
    return artifact, explainer


def load_metrics(path: Path = METRICS_PATH) -> dict[str, Any] | None:
    """Load saved training metrics & business ROI JSON."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def score_customer(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Score via FastAPI POST /predict if reachable, otherwise use local joblib fallback."""
    try:
        resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=5)
        if resp.ok:
            return resp.json(), "FastAPI Backend"
    except requests.RequestException:
        pass

    artifact, explainer = load_local_model()
    if artifact is None or explainer is None:
        return None, "Unavailable"

    customer = CustomerFeatures(**payload)
    result = predict_single_customer(customer=customer, artifact=artifact, explainer=explainer)
    return result.model_dump(), "Local Model Fallback"


def render_single_scorer_tab() -> None:
    """Tab 1: Interactive customer profile form + churn risk & SHAP explanation bars."""
    st.subheader("Score an Individual Customer")
    st.caption(
        "Adjust customer contract, tenure, billing, and services to inspect churn risk, "
        "expected retention net value, and top-3 SHAP risk drivers."
    )

    preset_col1, preset_col2, _ = st.columns([1, 1, 2])
    if preset_col1.button("Preset: High-Risk New Fiber User", use_container_width=True):
        st.session_state["preset"] = "high_risk"
    if preset_col2.button("Preset: Loyal 2-Year Customer", use_container_width=True):
        st.session_state["preset"] = "loyal"

    preset = st.session_state.get("preset", "high_risk")
    is_loyal = preset == "loyal"

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
                index=2 if is_loyal else 0,
            )
            tenure = st.slider("Tenure (Months)", 0, 72, value=54 if is_loyal else 3)
            monthly_charges = st.slider(
                "Monthly Charges ($)", 18.0, 120.0, value=62.0 if is_loyal else 94.5, step=0.5
            )
            default_total = round(tenure * monthly_charges, 2)
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=15000.0, value=default_total
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=1 if is_loyal else 0)

        with col2:
            internet = st.selectbox(
                "Internet Service",
                ["Fiber optic", "DSL", "No"],
                index=1 if is_loyal else 0,
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                index=3 if is_loyal else 0,
            )
            online_security = st.selectbox(
                "Online Security",
                ["No", "Yes", "No internet service"],
                index=1 if is_loyal else 0,
            )
            tech_support = st.selectbox(
                "Tech Support",
                ["No", "Yes", "No internet service"],
                index=1 if is_loyal else 0,
            )
            online_backup = st.selectbox(
                "Online Backup",
                ["No", "Yes", "No internet service"],
                index=1 if is_loyal else 0,
            )

        with col3:
            device_protection = st.selectbox(
                "Device Protection",
                ["No", "Yes", "No internet service"],
                index=1 if is_loyal else 0,
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"],
                index=0,
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"],
                index=0,
            )
            partner = st.selectbox("Partner", ["No", "Yes"], index=1 if is_loyal else 0)
            dependents = st.selectbox("Dependents", ["No", "Yes"], index=1 if is_loyal else 0)
            senior = st.selectbox("Senior Citizen", [0, 1], index=0)
            gender = st.selectbox("Gender", ["Female", "Male"], index=0)

        submitted = st.form_submit_button("Predict Churn & Retention Action", type="primary")

    if submitted:
        payload = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        result, source = score_customer(payload)
        if result is None:
            st.error("Model artifact not found. Run `python -m src.train` first.")
            return

        st.caption(f"Scored via: **{source}** · Model v{result['model_version']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Churn Probability", f"{result['churn_probability'] * 100:.1f}%")
        m2.metric("Risk Tier", result["risk_tier"])
        m3.metric("Recommended Action", result["recommended_action"])
        m4.metric(
            "Expected Net Value",
            f"${result['expected_net_value']:+.2f}",
            f"Threshold: {result['threshold_used']:.2f}",
        )

        # Horizontal SHAP driver bar chart
        factors_df = pd.DataFrame(result["top_risk_factors"])
        factors_df["color"] = factors_df["shap_value"].apply(
            lambda v: "#e74c3c" if v >= 0 else "#2ecc71"
        )
        fig = go.Figure(
            go.Bar(
                x=factors_df["shap_value"],
                y=factors_df["feature"],
                orientation="h",
                marker_color=factors_df["color"],
                text=[f"{v:+.3f}" for v in factors_df["shap_value"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Top-3 Customer Churn Risk Drivers (SHAP Log-Odds Contribution)",
            xaxis_title="SHAP Value (Red = Higher Churn Risk | Green = Lower Churn Risk)",
            yaxis={"autorange": "reversed"},
            height=300,
            margin={"l": 20, "r": 40, "t": 50, "b": 40},
        )
        st.plotly_chart(fig, use_container_width=True)


def render_model_and_roi_tab() -> None:
    """Tab 2: Baseline vs. LightGBM metrics, Profit-vs-Threshold curve, and Global SHAP."""
    metrics = load_metrics()
    if metrics is None:
        st.warning("No metrics found at `models/metrics.json`. Run `python -m src.train` first.")
        return

    st.subheader("1. Baseline vs. LightGBM Performance (5-Fold CV & 20% Holdout Test)")
    b_cv = metrics["baseline_logistic_regression"]["cv_5fold"]
    b_test = metrics["baseline_logistic_regression"]["test_holdout"]
    m_cv = metrics["lightgbm_classifier"]["cv_5fold"]
    m_test = metrics["lightgbm_classifier"]["test_holdout"]

    perf_df = pd.DataFrame(
        [
            {
                "Model": "Baseline (Logistic Regression)",
                "CV ROC-AUC": b_cv["roc_auc"],
                "Test ROC-AUC": b_test["roc_auc"],
                "Test PR-AUC": b_test["pr_auc"],
                "Test F1": b_test["f1"],
                "Precision": b_test["precision"],
                "Recall": b_test["recall"],
            },
            {
                "Model": "Main Model (LightGBM)",
                "CV ROC-AUC": m_cv["roc_auc"],
                "Test ROC-AUC": m_test["roc_auc"],
                "Test PR-AUC": m_test["pr_auc"],
                "Test F1": m_test["f1"],
                "Precision": m_test["precision"],
                "Recall": m_test["recall"],
            },
        ]
    )
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.subheader("2. Business Retention ROI & Threshold Optimization")
    roi = metrics["business_roi"]
    assump = roi["assumptions"]
    st.caption(
        f"Assumptions: Customer LTV = **${assump['ltv_usd']:.0f}** | "
        f"Retention Offer Cost = **${assump['offer_cost_usd']:.0f}** | "
        f"Offer Acceptance Rate = **{assump['acceptance_rate'] * 100:.0f}%** "
        f"(Theoretical Break-Even = 0.25)"
    )

    roi_df = pd.DataFrame(roi["test_holdout_comparison"])[
        [
            "strategy",
            "threshold",
            "targeted_customers",
            "true_positives",
            "campaign_cost_usd",
            "net_profit_usd",
            "roi_pct",
        ]
    ]
    roi_df.columns = [
        "Strategy",
        "Threshold",
        "Targeted Customers",
        "True Churners Targeted",
        "Campaign Cost ($)",
        "Net Retention Profit ($)",
        "ROI (%)",
    ]
    st.dataframe(roi_df, use_container_width=True, hide_index=True)

    curve_df = pd.DataFrame(roi["test_profit_curve"])
    opt_t = roi["optimal_threshold_from_cv"]
    profit_fig = px.line(
        curve_df,
        x="threshold",
        y="net_profit_usd",
        title="Net Retention Profit ($) vs. Decision Probability Threshold (Holdout Test Set)",
        labels={
            "threshold": "Churn Probability Decision Threshold",
            "net_profit_usd": "Net Retention Profit ($)",
        },
    )
    profit_fig.add_vline(
        x=0.50,
        line_dash="dash",
        line_color="gray",
        annotation_text="Default (0.50)",
        annotation_position="top right",
    )
    profit_fig.add_vline(
        x=opt_t,
        line_dash="solid",
        line_color="#2ecc71",
        annotation_text=f"CV-Optimized ({opt_t:.2f})",
        annotation_position="top left",
    )
    profit_fig.update_layout(height=380)
    st.plotly_chart(profit_fig, use_container_width=True)

    st.subheader("3. Global SHAP Feature Importance (Top 15 Drivers)")
    shap_df = pd.DataFrame(metrics["global_shap_top_15"])
    shap_fig = px.bar(
        shap_df.iloc[::-1],
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Mean |SHAP Value| Across Holdout Test Customers",
        labels={"mean_abs_shap": "Mean |SHAP| Impact on Churn Log-Odds", "feature": "Feature"},
    )
    shap_fig.update_layout(height=460)
    st.plotly_chart(shap_fig, use_container_width=True)


def main() -> None:
    """Run the 2-tab ChurnGuard ML Streamlit demo."""
    st.set_page_config(
        page_title="ChurnGuard ML | Churn Prediction & Retention ROI",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("🛡️ ChurnGuard ML — Customer Churn & Retention ROI")
    st.caption(
        "End-to-end subscription churn prediction with LightGBM, SHAP explainability, "
        "and profit-optimized retention targeting."
    )

    tab1, tab2 = st.tabs(["🎯 Single Customer Scorer", "📊 Model & Business Impact"])
    with tab1:
        render_single_scorer_tab()
    with tab2:
        render_model_and_roi_tab()


if __name__ == "__main__":
    main()
