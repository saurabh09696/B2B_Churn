"""Decision layer: rank accounts by Expected Value of retention action and assign risk tiers.

Formula (project spec v1.0, p. 6):
    expected_value = P(churn) * ARR * save_rate - action_cost

In Phase 1, `save_rate` is explicitly labeled an ASSUMPTION. In Phase 2, learned
per-account uplift from EconML's TLearner replaces the constant assumed `save_rate`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskTierThresholds:
    """Probability cutoffs derived from validation set predictions."""

    high_min: float
    medium_min: float


def compute_expected_value(
    churn_probability: np.ndarray | pd.Series,
    arr: np.ndarray | pd.Series,
    *,
    save_rate: float,
    action_cost: float,
) -> np.ndarray:
    """Compute expected net value per account in currency units (e.g., INR)."""
    p = np.asarray(churn_probability, dtype=float)
    revenue = np.asarray(arr, dtype=float)
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("churn_probability must lie in [0, 1].")
    if save_rate < 0.0 or save_rate > 1.0:
        raise ValueError("save_rate must lie in [0, 1].")
    if action_cost < 0.0:
        raise ValueError("action_cost cannot be negative.")
    return p * revenue * save_rate - action_cost


def fit_tier_thresholds(
    val_probabilities: np.ndarray | pd.Series,
    *,
    high_quantile: float = 0.85,
    medium_quantile: float = 0.60,
) -> RiskTierThresholds:
    """Set High / Medium / Low risk tier thresholds strictly from validation probabilities."""
    p = np.asarray(val_probabilities, dtype=float)
    if len(p) == 0:
        raise ValueError("Cannot derive risk tier thresholds from empty validation scores.")
    high_min = float(np.quantile(p, high_quantile))
    medium_min = float(np.quantile(p, medium_quantile))
    # Guarantee strict non-inverted ordering even on small/tied inputs.
    if medium_min > high_min:
        medium_min = high_min
    return RiskTierThresholds(high_min=round(high_min, 6), medium_min=round(medium_min, 6))


def assign_risk_tiers(
    churn_probability: np.ndarray | pd.Series,
    thresholds: RiskTierThresholds,
) -> list[str]:
    """Map probabilities to High / Medium / Low using validation-derived thresholds."""
    p = np.asarray(churn_probability, dtype=float)
    tiers: list[str] = []
    for val in p:
        if val >= thresholds.high_min:
            tiers.append("High")
        elif val >= thresholds.medium_min:
            tiers.append("Medium")
        else:
            tiers.append("Low")
    return tiers


def rank_accounts_for_action(
    scored_df: pd.DataFrame,
    *,
    save_rate: float,
    action_cost: float,
    thresholds: RiskTierThresholds,
    capacity: int | None = None,
    save_rate_is_assumption: bool = True,
) -> pd.DataFrame:
    """Attach EV, risk tier, and recommended_action flag ranked descending by expected value."""
    df = scored_df.copy()
    df["expected_value"] = np.round(
        compute_expected_value(
            df["churn_probability"],
            df["arr"],
            save_rate=save_rate,
            action_cost=action_cost,
        ),
        2,
    )
    df["risk_tier"] = assign_risk_tiers(df["churn_probability"], thresholds)
    df["save_rate_is_assumption"] = save_rate_is_assumption
    df = df.sort_values(
        by=["expected_value", "churn_probability"], ascending=[False, False]
    ).reset_index(drop=True)

    positive_mask = df["expected_value"] > 0
    selected = positive_mask & (df.index < capacity) if capacity is not None else positive_mask
    df["recommended_action"] = selected
    return df
