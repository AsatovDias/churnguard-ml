"""Tests for Telco data cleaning and leakage-free feature engineering pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import REQUIRED_FEATURE_COLUMNS, clean_telco_dataframe
from src.features import build_preprocessor, get_transformed_feature_names


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "C-001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.0,
                "TotalCharges": "   ",  # Blank string quirk in real IBM dataset
                "Churn": "Yes",
            },
            # Duplicate customerID should be dropped
            {
                "customerID": "C-001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.0,
                "TotalCharges": "   ",
                "Churn": "Yes",
            },
            {
                "customerID": "C-002",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 24,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 99.5,
                "TotalCharges": "2388.0",
                "Churn": "No",
            },
        ]
    )


def test_clean_telco_dataframe_handles_blank_total_charges_and_duplicates() -> None:
    cleaned = clean_telco_dataframe(_sample_raw_df())

    assert len(cleaned) == 2
    assert "customerID" not in cleaned.columns
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[1, "TotalCharges"] == 2388.0
    assert cleaned["Churn"].tolist() == [1, 0]


def test_clean_telco_dataframe_raises_on_missing_columns() -> None:
    bad_df = pd.DataFrame({"gender": ["Male"], "Churn": ["No"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_telco_dataframe(bad_df)


def test_feature_pipeline_creates_domain_features_with_no_nans() -> None:
    cleaned = clean_telco_dataframe(_sample_raw_df())
    X = cleaned[list(REQUIRED_FEATURE_COLUMNS)]

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    feature_names = get_transformed_feature_names(preprocessor)

    assert X_transformed.shape == (len(X), len(feature_names))
    assert not np.isnan(X_transformed).any()
    assert "avg_monthly_spend" in feature_names
    assert "tenure_to_charges_ratio" in feature_names
    assert "num_active_services" in feature_names
