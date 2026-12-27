"""Unit tests for canonical train/score feature contract."""

from __future__ import annotations

import pandas as pd
import pytest

from churn.features import (
    FEATURE_COLUMNS,
    assert_train_score_columns_match,
    validate_feature_frame,
)


@pytest.mark.unit
def test_validate_feature_frame_orders_columns_and_casts_types() -> None:
    df = pd.DataFrame(
        {
            "company_size": ["smb", "enterprise"],
            "industry": [None, "fintech"],
            "account_age_days": [120, 400],
            "arr": [500000, 2000000],
            "days_to_renewal": [30, 120],
            "seat_utilization": [0.4, 0.9],
            "usage_ratio": [None, 1.1],
            "late_invoices_90d": [2, 0],
            "tickets_90d": [3, 1],
            "open_tickets": [1, 0],
            "is_usage_history_complete": [True, True],
            "churned_next_90d": [1, 0],
        }
    )
    X = validate_feature_frame(df, require_target=True)
    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert X["is_usage_history_complete"].dtype.kind == "f"
    assert X["industry"].iloc[0] is None


@pytest.mark.unit
def test_forbidden_and_mismatched_columns_raise() -> None:
    df = pd.DataFrame({col: [1] for col in FEATURE_COLUMNS})
    with pytest.raises(ValueError, match="Forbidden columns"):
        validate_feature_frame(df, expected_columns=(*FEATURE_COLUMNS, "cancelled_at"))

    with pytest.raises(ValueError, match="Missing required feature columns"):
        validate_feature_frame(df.drop(columns=["usage_ratio"]))

    with pytest.raises(ValueError, match="mismatch"):
        assert_train_score_columns_match(["a", "b"], ["b", "a"])
