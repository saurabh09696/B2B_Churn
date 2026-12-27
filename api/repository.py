"""Parameterized PostgreSQL repository reading strictly from serving.v_latest_account_scores.

Power BI Desktop reads the exact same view, guaranteeing API == dashboard score parity.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Protocol

from sqlalchemy import Engine, text

# Canonical SQL shared conceptually with Power BI Desktop (see dashboard/POWER_BI_SPEC.md).
LATEST_SCORES_BY_ACCOUNT_SQL = text(
    """
    SELECT
        account_id,
        snapshot_date,
        churn_probability::float AS churn_probability,
        risk_tier,
        arr::float AS arr,
        expected_value::float AS expected_value,
        top_drivers,
        model_version,
        scored_at
    FROM serving.v_latest_account_scores
    WHERE account_id = :account_id
    """
)

TOP_AT_RISK_SQL = text(
    """
    SELECT
        account_id,
        snapshot_date,
        churn_probability::float AS churn_probability,
        risk_tier,
        arr::float AS arr,
        expected_value::float AS expected_value,
        top_drivers,
        model_version,
        scored_at
    FROM serving.v_latest_account_scores
    ORDER BY expected_value DESC, churn_probability DESC, account_id ASC
    LIMIT :limit
    """
)

HEALTH_SUMMARY_SQL = text(
    """
    SELECT
        MAX(snapshot_date) AS latest_snapshot_date,
        MAX(model_version) AS latest_model_version,
        COUNT(*)::int AS scored_accounts
    FROM serving.v_latest_account_scores
    """
)


class ScoreRepository(Protocol):
    def get_health(self) -> dict[str, Any]: ...
    def get_account_risk(self, account_id: str) -> dict[str, Any] | None: ...
    def get_at_risk_accounts(self, limit: int = 50) -> list[dict[str, Any]]: ...


class PostgresScoreRepository:
    """Concrete SQLAlchemy 2.x repository backed by serving.v_latest_account_scores."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def get_health(self) -> dict[str, Any]:
        with self._engine.connect() as conn:
            row = conn.execute(HEALTH_SUMMARY_SQL).mappings().one()
        snap: date | None = row["latest_snapshot_date"]
        return {
            "status": "ok",
            "database": "connected",
            "latest_snapshot_date": snap,
            "latest_model_version": row["latest_model_version"],
            "scored_accounts": int(row["scored_accounts"] or 0),
        }

    def get_account_risk(self, account_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = (
                conn.execute(LATEST_SCORES_BY_ACCOUNT_SQL, {"account_id": account_id})
                .mappings()
                .first()
            )
        return dict(row) if row is not None else None

    def get_at_risk_accounts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._engine.connect() as conn:
            rows = conn.execute(TOP_AT_RISK_SQL, {"limit": limit}).mappings().all()
        return [dict(r) for r in rows]
