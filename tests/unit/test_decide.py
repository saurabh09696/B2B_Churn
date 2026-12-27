"""Unit tests for Expected Value decision layer (verifies exact PDF p. 7 example)."""

from __future__ import annotations

import pandas as pd
import pytest

from churn.decide import (
    assign_risk_tiers,
    compute_expected_value,
    fit_tier_thresholds,
    rank_accounts_for_action,
)


@pytest.mark.unit
def test_pdf_expected_value_example() -> None:
    # PDF pp. 6-7 illustration: 25% save rate, ₹10,000 action cost.
    # Account A: 40% risk, ₹20,00,000 ARR -> ₹1,90,000 EV
    # Account B: 80% risk, ₹2,00,000 ARR  -> ₹30,000 EV
    ev = compute_expected_value(
        churn_probability=[0.40, 0.80],
        arr=[2_000_000, 200_000],
        save_rate=0.25,
        action_cost=10_000,
    )
    assert ev[0] == pytest.approx(190_000.0)
    assert ev[1] == pytest.approx(30_000.0)

    df = pd.DataFrame(
        {
            "account_id": ["B", "A", "C"],
            "churn_probability": [0.80, 0.40, 0.05],
            "arr": [200_000, 2_000_000, 100_000],  # C EV = -8,750 (negative!)
        }
    )
    thresholds = fit_tier_thresholds([0.1, 0.2, 0.4, 0.6, 0.8])
    ranked = rank_accounts_for_action(
        df,
        save_rate=0.25,
        action_cost=10_000,
        thresholds=thresholds,
        capacity=2,
        save_rate_is_assumption=True,
    )
    # Account A comes FIRST despite lower churn risk than B.
    assert list(ranked["account_id"]) == ["A", "B", "C"]
    assert list(ranked["recommended_action"]) == [True, True, False]
    assert bool(ranked["save_rate_is_assumption"].all()) is True


@pytest.mark.unit
def test_risk_tiers_ordering() -> None:
    thresholds = fit_tier_thresholds([0.05, 0.1, 0.2, 0.35, 0.5, 0.7])
    tiers = assign_risk_tiers([0.02, 0.40, 0.80], thresholds)
    assert tiers == ["Low", "Medium", "High"]
