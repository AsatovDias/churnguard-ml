"""Business ROI & decision-threshold optimization for customer retention campaigns."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_LTV_USD = 500.0
DEFAULT_OFFER_COST_USD = 50.0
DEFAULT_ACCEPTANCE_RATE = 0.40


def expected_customer_net_value(
    churn_prob: float,
    ltv: float = DEFAULT_LTV_USD,
    offer_cost: float = DEFAULT_OFFER_COST_USD,
    acceptance_rate: float = DEFAULT_ACCEPTANCE_RATE,
) -> float:
    """Expected net dollar value of sending a retention discount offer to one customer.

    Formula:
        E[Net Value] = churn_prob * (acceptance_rate * LTV) - offer_cost

    With default assumptions (LTV=$500, offer_cost=$50, acceptance_rate=40%):
        - Break-even probability is $50 / ($500 * 0.40) = 0.25.
        - True churner expected gain: 0.40 * $500 - $50 = +$150.
        - Non-churner expected loss: -$50 (wasted incentive).
    """
    return round(float(churn_prob) * (acceptance_rate * ltv) - offer_cost, 2)


def compute_retention_profit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    ltv: float = DEFAULT_LTV_USD,
    offer_cost: float = DEFAULT_OFFER_COST_USD,
    acceptance_rate: float = DEFAULT_ACCEPTANCE_RATE,
) -> dict[str, Any]:
    """Calculate campaign net retention profit and operational counts at a given threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    targeted = y_prob_arr >= threshold

    tp = int(np.sum(targeted & (y_true_arr == 1)))
    fp = int(np.sum(targeted & (y_true_arr == 0)))
    total_targeted = tp + fp

    gross_saved = tp * acceptance_rate * ltv
    total_cost = total_targeted * offer_cost
    net_profit = gross_saved - total_cost
    roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "targeted_customers": total_targeted,
        "true_positives": tp,
        "false_positives": fp,
        "gross_saved_usd": round(float(gross_saved), 2),
        "campaign_cost_usd": round(float(total_cost), 2),
        "net_profit_usd": round(float(net_profit), 2),
        "roi_pct": round(float(roi_pct), 1),
    }


def optimize_profit_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ltv: float = DEFAULT_LTV_USD,
    offer_cost: float = DEFAULT_OFFER_COST_USD,
    acceptance_rate: float = DEFAULT_ACCEPTANCE_RATE,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep probability thresholds (0.05..0.95) and return `(best_threshold, profit_curve)`."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve: list[dict[str, Any]] = []
    best_threshold = 0.50
    best_profit = float("-inf")

    for t in thresholds:
        stats = compute_retention_profit(
            y_true=y_true,
            y_prob=y_prob,
            threshold=float(t),
            ltv=ltv,
            offer_cost=offer_cost,
            acceptance_rate=acceptance_rate,
        )
        curve.append(stats)
        if stats["net_profit_usd"] > best_profit:
            best_profit = stats["net_profit_usd"]
            best_threshold = float(t)

    return best_threshold, curve


def compare_retention_strategies(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    optimal_threshold: float,
    ltv: float = DEFAULT_LTV_USD,
    offer_cost: float = DEFAULT_OFFER_COST_USD,
    acceptance_rate: float = DEFAULT_ACCEPTANCE_RATE,
) -> list[dict[str, Any]]:
    """Compare No-Model baseline, Default 0.50 threshold, and Profit-Optimized threshold."""
    no_model = {
        "strategy": "No Model (0% targeted)",
        "threshold": None,
        "targeted_customers": 0,
        "true_positives": 0,
        "false_positives": 0,
        "gross_saved_usd": 0.0,
        "campaign_cost_usd": 0.0,
        "net_profit_usd": 0.0,
        "roi_pct": 0.0,
    }
    default_50 = compute_retention_profit(
        y_true,
        y_prob,
        threshold=0.50,
        ltv=ltv,
        offer_cost=offer_cost,
        acceptance_rate=acceptance_rate,
    )
    default_50["strategy"] = "Default Threshold (0.50)"

    optimized = compute_retention_profit(
        y_true,
        y_prob,
        threshold=optimal_threshold,
        ltv=ltv,
        offer_cost=offer_cost,
        acceptance_rate=acceptance_rate,
    )
    optimized["strategy"] = f"Profit-Optimized ({optimal_threshold:.2f})"

    return [no_model, default_50, optimized]


def assign_risk_tier(churn_prob: float, optimal_threshold: float) -> str:
    """Bucket churn probability into intuitive Low / Medium / High business risk tiers."""
    if churn_prob >= max(optimal_threshold + 0.25, 0.60):
        return "High"
    if churn_prob >= optimal_threshold:
        return "Medium"
    return "Low"
