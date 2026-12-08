"""Tests for retention profit calculations and business threshold optimization."""

from __future__ import annotations

import numpy as np

from src.business import (
    assign_risk_tier,
    compare_retention_strategies,
    compute_retention_profit,
    expected_customer_net_value,
    optimize_profit_threshold,
)


def test_expected_customer_net_value_break_even_at_25_percent() -> None:
    # LTV=$500, offer_cost=$50, acceptance=40% -> break-even at p = 50 / 200 = 0.25
    assert expected_customer_net_value(0.25) == 0.0
    assert expected_customer_net_value(0.75) == 100.0
    assert expected_customer_net_value(0.0) == -50.0


def test_optimize_profit_threshold_beats_default_threshold() -> None:
    # True churners clustered around p=0.35 (missed by 0.50 default, captured by ~0.30)
    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_prob = np.array([0.42, 0.38, 0.36, 0.33, 0.65, 0.12, 0.10, 0.08, 0.15, 0.20])

    best_t, curve = optimize_profit_threshold(y_true, y_prob)
    default_profit = compute_retention_profit(y_true, y_prob, threshold=0.50)["net_profit_usd"]
    best_profit = compute_retention_profit(y_true, y_prob, threshold=best_t)["net_profit_usd"]

    assert len(curve) > 50
    assert best_t < 0.50
    assert best_profit > default_profit


def test_compare_retention_strategies_and_risk_tiers() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.80, 0.35, 0.20, 0.05])

    strategies = compare_retention_strategies(y_true, y_prob, optimal_threshold=0.30)
    assert len(strategies) == 3
    assert strategies[0]["net_profit_usd"] == 0.0
    assert strategies[2]["net_profit_usd"] >= strategies[1]["net_profit_usd"]

    assert assign_risk_tier(0.10, optimal_threshold=0.30) == "Low"
    assert assign_risk_tier(0.40, optimal_threshold=0.30) == "Medium"
    assert assign_risk_tier(0.80, optimal_threshold=0.30) == "High"
