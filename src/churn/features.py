"""Canonical feature contract shared between training, evaluation, and batch scoring.

Guarantees train == score columns and blocks forbidden target/ID/hidden columns.
"""

from __future__ import annotations

import pandas as pd

ID_COLUMNS: tuple[str, ...] = ("account_id", "snapshot_date")
TARGET_COLUMN: str = "churned_next_90d"

NUMERIC_FEATURES: tuple[str, ...] = (
    "account_age_days",
    "arr",
    "days_to_renewal",
    "seat_utilization",
    "usage_ratio",
    "late_invoices_90d",
    "tickets_90d",
    "open_tickets",
    "is_usage_history_complete",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "industry",
    "company_size",
)

FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "cancelled_at",
        "end_date",
        "latent_risk",
        "segment_archetype",
        "true_cate_churn_delta",
        TARGET_COLUMN,
    }
)


def validate_feature_frame(
    df: pd.DataFrame,
    *,
    expected_columns: tuple[str, ...] = FEATURE_COLUMNS,
    require_target: bool = False,
) -> pd.DataFrame:
    """Validate required columns exist and return ordered feature matrix copy."""
    leaked = set(expected_columns).intersection(FORBIDDEN_COLUMNS)
    if leaked:
        raise ValueError(f"Forbidden columns present in feature contract: {sorted(leaked)}")

    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    if require_target and TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing required target column: '{TARGET_COLUMN}'")

    X = df.loc[:, list(expected_columns)].copy()
    # Cast boolean flag to int cleanly for sklearn numeric imputation/scaling.
    if "is_usage_history_complete" in X.columns:
        X["is_usage_history_complete"] = X["is_usage_history_complete"].astype(float)
    for col in NUMERIC_FEATURES:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype("object").where(X[col].notna(), None)
    return X


def assert_train_score_columns_match(
    train_columns: list[str] | tuple[str, ...],
    score_columns: list[str] | tuple[str, ...],
) -> None:
    """Fail loudly if scoring features differ from training features or order."""
    if list(train_columns) != list(score_columns):
        raise ValueError(
            "Train/score feature column mismatch!\n"
            f"  train: {list(train_columns)}\n"
            f"  score: {list(score_columns)}"
        )
