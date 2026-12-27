"""Fast mocked unit tests for FastAPI endpoints (no PostgreSQL required)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_repository


class FakeScoreRepository:
    def __init__(self) -> None:
        now = datetime(2026, 12, 27, 15, 0, tzinfo=UTC)
        self._rows = [
            {
                "account_id": "ACC-00001",
                "snapshot_date": date(2025, 9, 30),
                "churn_probability": 0.45,
                "risk_tier": "High",
                "arr": 2_000_000.0,
                "expected_value": 215_000.0,
                "top_drivers": [
                    {
                        "feature": "num__seat_utilization",
                        "impact": 1.21,
                        "direction": "increases_risk",
                        "note": "model_score_driver_not_causal",
                    }
                ],
                "model_version": "churn-v2",
                "scored_at": now,
            },
            {
                "account_id": "ACC-00002",
                "snapshot_date": date(2025, 9, 30),
                "churn_probability": 0.80,
                "risk_tier": "High",
                "arr": 200_000.0,
                "expected_value": 30_000.0,
                "top_drivers": [
                    {
                        "feature": "num__late_invoices_90d",
                        "impact": 0.92,
                        "direction": "increases_risk",
                        "note": "model_score_driver_not_causal",
                    }
                ],
                "model_version": "churn-v2",
                "scored_at": now,
            },
        ]

    def get_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "database": "connected",
            "latest_snapshot_date": date(2025, 9, 30),
            "latest_model_version": "churn-v2",
            "scored_accounts": len(self._rows),
        }

    def get_account_risk(self, account_id: str) -> dict[str, Any] | None:
        return next((r for r in self._rows if r["account_id"] == account_id), None)

    def get_at_risk_accounts(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._rows[:limit]


@pytest.fixture
def client():
    app.dependency_overrides[get_repository] = lambda: FakeScoreRepository()
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


@pytest.mark.unit
def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["latest_model_version"] == "churn-v2"
    assert body["scored_accounts"] == 2


@pytest.mark.unit
def test_account_risk_found_and_404(client: TestClient) -> None:
    ok = client.get("/accounts/ACC-00001/risk")
    assert ok.status_code == 200
    data = ok.json()
    assert data["account_id"] == "ACC-00001"
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["top_drivers"][0]["note"] == "model_score_driver_not_causal"

    missing = client.get("/accounts/ACC-DOES-NOT-EXIST/risk")
    assert missing.status_code == 404


@pytest.mark.unit
def test_at_risk_ranking_and_limit_validation(client: TestClient) -> None:
    resp = client.get("/accounts/at-risk?limit=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["save_rate_is_assumption"] is True
    assert body["accounts"][0]["account_id"] == "ACC-00001"

    bad = client.get("/accounts/at-risk?limit=999")
    assert bad.status_code == 422
