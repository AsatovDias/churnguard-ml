"""Data ingestion and validation for the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

TELCO_CSV_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_RAW_PATH = Path("data/raw/telco_churn.csv")

REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
)
TARGET_COLUMN = "Churn"


def download_telco_dataset(
    output_path: Path = DEFAULT_RAW_PATH,
    force: bool = False,
) -> Path:
    """Download the public IBM Telco Customer Churn CSV and cache it locally."""
    if output_path.exists() and not force:
        logger.info("Using cached dataset at %s", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Telco Customer Churn dataset from %s", TELCO_CSV_URL)
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        response = client.get(TELCO_CSV_URL)
        response.raise_for_status()
        output_path.write_text(response.text, encoding="utf-8")

    logger.info("Saved dataset to %s (%d bytes)", output_path, output_path.stat().st_size)
    return output_path


def clean_telco_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate raw Telco churn data.

    Handles:
    - Stripping whitespace from string columns
    - Dropping duplicate customer IDs / exact duplicate rows
    - Converting blank `TotalCharges` strings (for tenure == 0) cleanly to `tenure * MonthlyCharges`
    - Casting numeric columns and encoding `Churn` as binary (1 = Yes, 0 = No)
    """
    cleaned = df.copy()

    # Validate required schema
    expected = set(REQUIRED_FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing_cols = expected - set(cleaned.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    # Strip whitespace in object/string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Drop duplicate customer records before removing identifier column
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["customerID"], keep="first")
        cleaned = cleaned.drop(columns=["customerID"])
    else:
        cleaned = cleaned.drop_duplicates(keep="first")

    # Cast numeric columns cleanly
    cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="raise").astype(int)
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="raise").astype(int)
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="raise").astype(
        float
    )

    # Known dataset quirk: 11 rows with tenure == 0 have blank strings in TotalCharges
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    missing_total = cleaned["TotalCharges"].isna()
    if missing_total.any():
        logger.info(
            "Imputing %d missing TotalCharges values with tenure * MonthlyCharges",
            int(missing_total.sum()),
        )
        cleaned.loc[missing_total, "TotalCharges"] = (
            cleaned.loc[missing_total, "tenure"] * cleaned.loc[missing_total, "MonthlyCharges"]
        )
    cleaned["TotalCharges"] = cleaned["TotalCharges"].astype(float)

    # Encode binary target (compatible with both pandas 2.x object and pandas 3.x str dtypes)
    if not pd.api.types.is_numeric_dtype(cleaned[TARGET_COLUMN]):
        target_map = {"Yes": 1, "No": 0, "1": 1, "0": 0}
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip().map(target_map)

    if cleaned[TARGET_COLUMN].isna().any():
        raise ValueError("Target column `Churn` contains unexpected values.")
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    # Reorder columns predictably
    ordered_cols = list(REQUIRED_FEATURE_COLUMNS) + [TARGET_COLUMN]
    return cleaned[ordered_cols].reset_index(drop=True)


def load_telco_data(
    raw_path: Path = DEFAULT_RAW_PATH,
    force_download: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Ensure dataset is downloaded, clean it, and return `(X, y)`."""
    csv_path = download_telco_dataset(output_path=raw_path, force=force_download)
    raw_df = pd.read_csv(csv_path)
    clean_df = clean_telco_dataframe(raw_df)
    X = clean_df[list(REQUIRED_FEATURE_COLUMNS)].copy()
    y = clean_df[TARGET_COLUMN].copy()
    return X, y
