"""Leakage-free scikit-learn feature engineering and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADDON_SERVICE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

NUMERIC_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "tenure_to_charges_ratio",
    "num_active_services",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer creating domain-specific telecom churn features inside a Pipeline."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> TelcoFeatureEngineer:
        """No-op fit for stateless feature creation."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add engineered spend, tenure ratio, and active-service count features."""
        df = X.copy()

        tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(float)
        monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).astype(float)
        total = pd.to_numeric(df["TotalCharges"], errors="coerce")
        total = total.fillna(tenure * monthly).astype(float)

        df["tenure"] = tenure
        df["MonthlyCharges"] = monthly
        df["TotalCharges"] = total

        # 1. Average historical monthly spend (guards against division by zero for new customers)
        df["avg_monthly_spend"] = np.where(tenure > 0, total / tenure, monthly)

        # 2. Tenure relative to monthly bill (low tenure + high bill = high early-churn risk)
        df["tenure_to_charges_ratio"] = tenure / (monthly + 1.0)

        # 3. Bundle stickiness: total count of active telecom/internet add-on services
        active_count = np.zeros(len(df), dtype=float)
        for col in ADDON_SERVICE_COLUMNS:
            active_count += (df[col].astype(str).str.strip() == "Yes").astype(float).to_numpy()
        active_count += (df["InternetService"].astype(str).str.strip() != "No").astype(float)
        df["num_active_services"] = active_count

        # Keep SeniorCitizen string-encoded for clean one-hot naming
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

        return df


def build_preprocessor() -> Pipeline:
    """Build a leakage-safe preprocessing Pipeline (feature engineering + ColumnTransformer)."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", TelcoFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract clean output feature names from a fitted preprocessing Pipeline."""
    ct: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]
