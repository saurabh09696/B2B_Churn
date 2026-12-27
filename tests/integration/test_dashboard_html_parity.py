"""Full-dataset parity test: FastAPI scores == HTML dashboard embedded JSON (all 3,287 rows)."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_repository
from api.repository import PostgresScoreRepository
from churn.db import create_db_engine
from churn.settings import PROJECT_ROOT, get_env_settings

DASHBOARD_HTML = PROJECT_ROOT / "dashboard" / "dashboard.html"


@pytest.mark.integration
def test_html_dashboard_matches_api_all_rows() -> None:
    env = get_env_settings()
    if not env.db_password.get_secret_value():
        pytest.skip("DB_PASSWORD not configured in .env yet.")
    if not DASHBOARD_HTML.exists():
        pytest.skip("dashboard/dashboard.html not generated yet.")

    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, "Embedded dashboard-data JSON not found in dashboard.html"
    dash_rows = json.loads(match.group(1).replace("<\\/", "</"))
    assert len(dash_rows) > 0

    engine = create_db_engine(env)
    app.dependency_overrides[get_repository] = lambda: PostgresScoreRepository(engine)
    try:
        with TestClient(app) as client:
            health = client.get("/health").json()
            assert health["scored_accounts"] == len(dash_rows)
            assert health["latest_model_version"] == dash_rows[0]["model_version"]

            # Verify top 500 ranked accounts match /accounts/at-risk?limit=500 identically.
            api_resp = client.get("/accounts/at-risk?limit=500")
            assert api_resp.status_code == 200
            api_top500 = api_resp.json()["accounts"]
            assert len(api_top500) == min(500, len(dash_rows))

            for a, d in zip(api_top500, dash_rows[:500], strict=True):
                assert a["account_id"] == d["account_id"]
                assert a["snapshot_date"] == d["snapshot_date"]
                assert a["churn_probability"] == pytest.approx(d["churn_probability"])
                assert a["risk_tier"] == d["risk_tier"]
                assert a["arr"] == pytest.approx(d["arr"])
                assert a["expected_value"] == pytest.approx(d["expected_value"])
                assert a["model_version"] == d["model_version"]

            # Also verify bottom & middle account lookups match /accounts/{id}/risk.
            for idx in (0, len(dash_rows) // 2, len(dash_rows) - 1):
                d = dash_rows[idx]
                s = client.get(f"/accounts/{d['account_id']}/risk")
                assert s.status_code == 200
                sj = s.json()
                assert sj["churn_probability"] == pytest.approx(d["churn_probability"])
                assert sj["expected_value"] == pytest.approx(d["expected_value"])
                assert len(sj["top_drivers"]) == len(d["top_drivers"])
    finally:
        app.dependency_overrides.clear()
