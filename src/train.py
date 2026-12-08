"""Model training, 5-fold CV comparison, threshold ROI optimization, and SHAP export."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src import __version__
from src.business import (
    DEFAULT_ACCEPTANCE_RATE,
    DEFAULT_LTV_USD,
    DEFAULT_OFFER_COST_USD,
    compare_retention_strategies,
    optimize_profit_threshold,
)
from src.data import DEFAULT_RAW_PATH, load_telco_data
from src.features import build_preprocessor, get_transformed_feature_names

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
MODEL_ARTIFACT_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
README_PATH = Path("README.md")

METRICS_START = "<!-- METRICS_TABLE_START -->"
METRICS_END = "<!-- METRICS_TABLE_END -->"
ROI_START = "<!-- ROI_TABLE_START -->"
ROI_END = "<!-- ROI_TABLE_END -->"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, Precision, and Recall at a given threshold."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
    }


def _extract_positive_shap_values(shap_output: Any) -> np.ndarray:
    """Normalize SHAP TreeExplainer outputs across LightGBM / SHAP versions to shape (n, p)."""
    if isinstance(shap_output, list):
        # Older SHAP returns [class_0_matrix, class_1_matrix]
        return np.asarray(shap_output[1], dtype=float)
    arr = np.asarray(shap_output, dtype=float)
    if arr.ndim == 3:
        # Newer SHAP can return (n_samples, n_features, 2)
        return arr[:, :, 1]
    return arr


def build_baseline_pipeline() -> Pipeline:
    """Balanced Logistic Regression baseline inside a leakage-free Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_lgbm_pipeline() -> Pipeline:
    """LightGBM classifier inside a leakage-free Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.04,
                    num_leaves=15,
                    min_child_samples=30,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    class_weight="balanced",
                    random_state=42,
                    verbose=-1,
                ),
            ),
        ]
    )


def format_metrics_markdown(metrics: dict[str, Any]) -> str:
    """Render Baseline vs. LightGBM holdout & 5-fold CV comparison table."""
    b_cv = metrics["baseline_logistic_regression"]["cv_5fold"]
    b_test = metrics["baseline_logistic_regression"]["test_holdout"]
    m_cv = metrics["lightgbm_classifier"]["cv_5fold"]
    m_test = metrics["lightgbm_classifier"]["test_holdout"]

    lines = [
        "| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **Baseline (Logistic Regression)** | {b_cv['roc_auc']:.4f} | "
            f"{b_test['roc_auc']:.4f} | {b_test['pr_auc']:.4f} | {b_test['f1']:.4f} | "
            f"{b_test['precision']:.4f} | {b_test['recall']:.4f} |"
        ),
        (
            f"| **Main Model (LightGBM)** | **{m_cv['roc_auc']:.4f}** | "
            f"**{m_test['roc_auc']:.4f}** | **{m_test['pr_auc']:.4f}** | "
            f"**{m_test['f1']:.4f}** | {m_test['precision']:.4f} | {m_test['recall']:.4f} |"
        ),
    ]
    return "\n".join(lines)


def format_roi_markdown(strategies: list[dict[str, Any]]) -> str:
    """Render Business ROI strategy comparison table in USD."""
    lines = [
        (
            "| Strategy | Threshold | Targeted Customers | True Churners Saved* | "
            "Campaign Cost | Net Retention Profit | ROI |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in strategies:
        t_str = f"{s['threshold']:.2f}" if s["threshold"] is not None else "—"
        expected_saved = s["true_positives"] * DEFAULT_ACCEPTANCE_RATE
        profit_fmt = f"**${s['net_profit_usd']:,.2f}**"
        lines.append(
            f"| {s['strategy']} | {t_str} | {s['targeted_customers']} | "
            f"{expected_saved:.1f} | ${s['campaign_cost_usd']:,.2f} | "
            f"{profit_fmt} | {s['roi_pct']:.1f}% |"
        )
    return "\n".join(lines)


def _replace_between_markers(text: str, start: str, end: str, body: str) -> str:
    pattern = re.compile(rf"{re.escape(start)}.*?{re.escape(end)}", flags=re.DOTALL)
    if not pattern.search(text):
        return text
    return pattern.sub(f"{start}\n{body}\n{end}", text, count=1)


def update_readme_tables(metrics: dict[str, Any], readme_path: Path = README_PATH) -> bool:
    """Inject real model metrics and business ROI tables into README.md."""
    if not readme_path.exists():
        return False
    content = readme_path.read_text(encoding="utf-8")
    content = _replace_between_markers(
        content, METRICS_START, METRICS_END, format_metrics_markdown(metrics)
    )
    content = _replace_between_markers(
        content,
        ROI_START,
        ROI_END,
        format_roi_markdown(metrics["business_roi"]["test_holdout_comparison"]),
    )
    readme_path.write_text(content, encoding="utf-8")
    return True


def train_and_evaluate(
    raw_path: Path = DEFAULT_RAW_PATH,
    models_dir: Path = MODELS_DIR,
    update_readme: bool = False,
    readme_path: Path = README_PATH,
) -> dict[str, Any]:
    """Run the full training, CV evaluation, threshold optimization, and SHAP pipeline."""
    X, y = load_telco_data(raw_path=raw_path)
    logger.info("Loaded clean dataset: %d rows, churn rate = %.2f%%", len(X), y.mean() * 100)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Baseline: Balanced Logistic Regression
    baseline_pipe = build_baseline_pipeline()
    baseline_oof = cross_val_predict(
        baseline_pipe, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    baseline_pipe.fit(X_train, y_train)
    baseline_test_prob = baseline_pipe.predict_proba(X_test)[:, 1]

    # 2. Main Model: LightGBM Classifier
    lgbm_pipe = build_lgbm_pipeline()
    lgbm_oof = cross_val_predict(lgbm_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    lgbm_pipe.fit(X_train, y_train)
    lgbm_test_prob = lgbm_pipe.predict_proba(X_test)[:, 1]

    # 3. Business Threshold Optimization on TRAIN out-of-fold predictions (prevents test leakage!)
    optimal_threshold, _ = optimize_profit_threshold(
        y_true=y_train.to_numpy(),
        y_prob=lgbm_oof,
        ltv=DEFAULT_LTV_USD,
        offer_cost=DEFAULT_OFFER_COST_USD,
        acceptance_rate=DEFAULT_ACCEPTANCE_RATE,
    )
    # Evaluate profit curve & strategy comparison on untouched 20% holdout test set
    _, test_profit_curve = optimize_profit_threshold(
        y_true=y_test.to_numpy(),
        y_prob=lgbm_test_prob,
        ltv=DEFAULT_LTV_USD,
        offer_cost=DEFAULT_OFFER_COST_USD,
        acceptance_rate=DEFAULT_ACCEPTANCE_RATE,
    )
    test_roi_comparison = compare_retention_strategies(
        y_true=y_test.to_numpy(),
        y_prob=lgbm_test_prob,
        optimal_threshold=optimal_threshold,
        ltv=DEFAULT_LTV_USD,
        offer_cost=DEFAULT_OFFER_COST_USD,
        acceptance_rate=DEFAULT_ACCEPTANCE_RATE,
    )

    # 4. Global SHAP Explainability on holdout test matrix
    preprocessor: Pipeline = lgbm_pipe.named_steps["preprocessor"]
    classifier: LGBMClassifier = lgbm_pipe.named_steps["classifier"]
    feature_names = get_transformed_feature_names(preprocessor)
    X_test_transformed = pd.DataFrame(
        preprocessor.transform(X_test),
        columns=feature_names,
    )
    explainer = shap.TreeExplainer(classifier)
    shap_values = _extract_positive_shap_values(explainer.shap_values(X_test_transformed))
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:15]
    global_shap = [
        {
            "feature": feature_names[idx],
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
        }
        for idx in top_indices
    ]

    # 5. Save model artifact + metrics JSON
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_version": __version__,
        "model_name": "LightGBMClassifier",
        "pipeline": lgbm_pipe,
        "feature_names": feature_names,
        "optimal_threshold": optimal_threshold,
        "business_assumptions": {
            "ltv_usd": DEFAULT_LTV_USD,
            "offer_cost_usd": DEFAULT_OFFER_COST_USD,
            "acceptance_rate": DEFAULT_ACCEPTANCE_RATE,
        },
    }
    joblib.dump(artifact, models_dir / "churn_model.joblib")

    metrics: dict[str, Any] = {
        "model_version": __version__,
        "dataset": {
            "total_rows": int(len(X)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 4),
        },
        "baseline_logistic_regression": {
            "cv_5fold": compute_classification_metrics(y_train.to_numpy(), baseline_oof, 0.50),
            "test_holdout": compute_classification_metrics(
                y_test.to_numpy(), baseline_test_prob, 0.50
            ),
        },
        "lightgbm_classifier": {
            "cv_5fold": compute_classification_metrics(y_train.to_numpy(), lgbm_oof, 0.50),
            "test_holdout": compute_classification_metrics(y_test.to_numpy(), lgbm_test_prob, 0.50),
            "test_holdout_at_optimal_threshold": compute_classification_metrics(
                y_test.to_numpy(), lgbm_test_prob, optimal_threshold
            ),
        },
        "business_roi": {
            "assumptions": {
                "ltv_usd": DEFAULT_LTV_USD,
                "offer_cost_usd": DEFAULT_OFFER_COST_USD,
                "acceptance_rate": DEFAULT_ACCEPTANCE_RATE,
            },
            "optimal_threshold_from_cv": optimal_threshold,
            "test_holdout_comparison": test_roi_comparison,
            "test_profit_curve": test_profit_curve,
        },
        "global_shap_top_15": global_shap,
    }

    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if update_readme:
        update_readme_tables(metrics, readme_path=readme_path)

    logger.info(
        "Training complete | Optimal threshold=%.2f | Test ROC-AUC=%.4f | Net Profit=$%.2f",
        optimal_threshold,
        metrics["lightgbm_classifier"]["test_holdout"]["roc_auc"],
        test_roi_comparison[-1]["net_profit_usd"],
    )
    return metrics


def main() -> None:
    """CLI entrypoint for `python -m src.train`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train ChurnGuard ML models and optimize ROI.")
    parser.add_argument("--update-readme", action="store_true", help="Inject results into README.")
    args = parser.parse_args()

    metrics = train_and_evaluate(update_readme=args.update_readme)
    print("\n=== Model Performance (5-Fold CV & 20% Holdout Test) ===\n")
    print(format_metrics_markdown(metrics))
    print("\n=== Retention ROI Comparison (20% Holdout Test Set) ===\n")
    print(format_roi_markdown(metrics["business_roi"]["test_holdout_comparison"]))


if __name__ == "__main__":
    main()
