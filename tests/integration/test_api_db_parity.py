"""Live parity test proving FastAPI and Power BI SQL view return identical scores."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.main import app, get_repository
from api.repository import PostgresScoreRepository
from churn.db import create_db_engine
from churn.settings import get_env_settings


@pytest.mark.integration
def test_api_matches_dashboard_view_exactly() -> None:
    env = get_env_settings()
    if not env.db_password.get_secret_value():
        pytest.skip("DB_PASSWORD not configured in .env yet.")

    engine = create_db_engine(env)
    app.dependency_overrides[get_repository] = lambda: PostgresScoreRepository(engine)
    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            h_body = health.json()
            assert h_body["scored_accounts"] > 0

            # Query the exact same view Power BI Desktop connects to.
            with engine.connect() as conn:
                db_rows = (
                    conn.execute(
                        text(
                            """
                            SELECT
                                account_id,
                                snapshot_date::text AS snapshot_date,
                                churn_probability::float AS churn_probability,
                                risk_tier,
                                arr::float AS arr,
                                expected_value::float AS expected_value,
                                model_version
                            FROM serving.v_latest_account_scores
                            ORDER BY expected_value DESC, churn_probability DESC, account_id ASC
                            LIMIT 10
                            """
                        )
                    )
                    .mappings()
                    .all()
                )

            api_list = client.get("/accounts/at-risk?limit=10")
            assert api_list.status_code == 200
            api_accounts = api_list.json()["accounts"]
            assert len(api_accounts) == len(db_rows) == 10

            # Every top-10 row must match Power BI SQL view identically.
            for api_row, db_row in zip(api_accounts, db_rows, strict=True):
                assert api_row["account_id"] == db_row["account_id"]
                assert api_row["snapshot_date"] == db_row["snapshot_date"]
                assert api_row["churn_probability"] == pytest.approx(db_row["churn_probability"])
                assert api_row["risk_tier"] == db_row["risk_tier"]
                assert api_row["arr"] == pytest.approx(db_row["arr"])
                assert api_row["expected_value"] == pytest.approx(db_row["expected_value"])
                assert api_row["model_version"] == db_row["model_version"]

                # Individual lookup endpoint must also return the exact same score.
                single = client.get(f"/accounts/{db_row['account_id']}/risk")
                assert single.status_code == 200
                s_row = single.json()
                assert s_row["churn_probability"] == pytest.approx(db_row["churn_probability"])
                assert s_row["expected_value"] == pytest.approx(db_row["expected_value"])

            # Unknown account must return 404.
            assert client.get("/accounts/ACC-UNKNOWN-99999/risk").status_code == 404
    finally:
        app.dependency_overrides.clear()
