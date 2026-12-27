"""Batch scorer: loads trained bundle, ranks accounts by EV, writes to serving.account_scores.

Example:
    python -m churn.score --version logreg-v1
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sqlalchemy import text

from churn.db import create_db_engine
from churn.decide import RiskTierThresholds, rank_accounts_for_action
from churn.explain import explain_predictions
from churn.features import (
    FEATURE_COLUMNS,
    assert_train_score_columns_match,
    validate_feature_frame,
)
from churn.metrics import validate_probabilities
from churn.settings import AppConfig, load_app_config
from churn.train import DEFAULT_MODEL_DIR

logger = logging.getLogger(__name__)


def score_snapshot_dataframe(
    bundle: dict[str, Any],
    snapshot_df: pd.DataFrame,
    *,
    app_config: AppConfig | None = None,
    top_n_drivers: int = 3,
) -> pd.DataFrame:
    """Score a single snapshot DataFrame and return rows ready for serving.account_scores."""
    cfg = app_config or load_app_config()
    assert_train_score_columns_match(bundle["feature_columns"], FEATURE_COLUMNS)

    X = validate_feature_frame(snapshot_df, expected_columns=tuple(bundle["feature_columns"]))
    probs = validate_probabilities(bundle["calibrated_model"].predict_proba(X)[:, 1])
    drivers = explain_predictions(
        bundle["base_pipeline"],
        X,
        model_family=str(bundle.get("model_family", "logreg_baseline")),
        top_n=top_n_drivers,
    )
    thresholds = RiskTierThresholds(**bundle["risk_tier_thresholds"])

    base = pd.DataFrame(
        {
            "account_id": snapshot_df["account_id"].to_numpy(),
            "snapshot_date": pd.to_datetime(snapshot_df["snapshot_date"]).dt.date.to_numpy(),
            "churn_probability": probs.round(6),
            "arr": pd.to_numeric(snapshot_df["arr"]).to_numpy(),
            "top_drivers": drivers,
            "model_version": bundle.get("model_version", "logreg-v1"),
        }
    )

    ranked = rank_accounts_for_action(
        base,
        save_rate=cfg.decision.save_rate_assumption,
        action_cost=cfg.decision.action_cost_inr,
        thresholds=thresholds,
        capacity=cfg.decision.monthly_capacity,
        save_rate_is_assumption=cfg.decision.save_rate_is_assumption,
    )
    return ranked


def write_scores_to_db(scored_df: pd.DataFrame, schema: str = "serving") -> int:
    """Atomically upsert batch scores into serving.account_scores."""
    if scored_df.empty:
        return 0

    engine = create_db_engine()
    upsert_sql = text(
        f"""
        INSERT INTO {schema}.account_scores (
            account_id, snapshot_date, churn_probability, risk_tier,
            arr, expected_value, top_drivers, model_version
        )
        VALUES (
            :account_id, :snapshot_date, :churn_probability, :risk_tier,
            :arr, :expected_value, CAST(:top_drivers AS jsonb), :model_version
        )
        ON CONFLICT (account_id, snapshot_date, model_version)
        DO UPDATE SET
            churn_probability = EXCLUDED.churn_probability,
            risk_tier = EXCLUDED.risk_tier,
            arr = EXCLUDED.arr,
            expected_value = EXCLUDED.expected_value,
            top_drivers = EXCLUDED.top_drivers,
            scored_at = NOW()
        """
    )

    records = [
        {
            "account_id": str(row.account_id),
            "snapshot_date": row.snapshot_date,
            "churn_probability": float(row.churn_probability),
            "risk_tier": str(row.risk_tier),
            "arr": float(row.arr),
            "expected_value": float(row.expected_value),
            "top_drivers": json.dumps(row.top_drivers),
            "model_version": str(row.model_version),
        }
        for row in scored_df.itertuples(index=False)
    ]

    with engine.begin() as conn:
        conn.execute(upsert_sql, records)
    return len(records)


def load_snapshot_from_db(
    snapshot_date: date | None = None,
    schema: str = "marts",
) -> pd.DataFrame:
    """Load target (or latest available) snapshot from marts.fct_account_monthly_features."""
    engine = create_db_engine()
    with engine.connect() as conn:
        if snapshot_date is None:
            target = conn.execute(
                text(f"SELECT MAX(snapshot_date) FROM {schema}.fct_account_monthly_features")
            ).scalar_one()
        else:
            target = snapshot_date
        if target is None:
            raise ValueError(f"{schema}.fct_account_monthly_features is empty.")
        return pd.read_sql(
            text(
                f"SELECT * FROM {schema}.fct_account_monthly_features "
                "WHERE snapshot_date = :snap ORDER BY account_id"
            ),
            conn,
            params={"snap": target},
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-score latest snapshot into PostgreSQL")
    parser.add_argument("--version", default="logreg-v1")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional explicit path to .joblib model bundle",
    )
    parser.add_argument(
        "--snapshot-date",
        type=date.fromisoformat,
        default=None,
        help="ISO date (YYYY-MM-DD); defaults to latest snapshot in marts table",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    cfg = load_app_config()
    bundle_path = args.model_path or (DEFAULT_MODEL_DIR / f"{args.version}.joblib")
    bundle = joblib.load(bundle_path)
    bundle["model_version"] = args.version

    snapshot_df = load_snapshot_from_db(
        snapshot_date=args.snapshot_date,
        schema=cfg.schemas.marts,
    )
    scored_df = score_snapshot_dataframe(bundle, snapshot_df, app_config=cfg)
    written = write_scores_to_db(scored_df, schema=cfg.schemas.serving)
    logger.info(
        "Scored and wrote %d rows for snapshot=%s model=%s",
        written,
        scored_df["snapshot_date"].iloc[0] if not scored_df.empty else "none",
        args.version,
    )


if __name__ == "__main__":
    main()
