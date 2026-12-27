"""Database integration checks for M1 raw & sim_hidden tables (runs when DB is configured)."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from churn.db import create_db_engine
from churn.settings import get_env_settings


@pytest.mark.integration
def test_raw_tables_populated_and_fk_clean() -> None:
    env = get_env_settings()
    if not env.db_password.get_secret_value():
        pytest.skip("DB_PASSWORD not configured in .env yet.")

    engine = create_db_engine(env)
    with engine.connect() as conn:
        for tbl in (
            "raw.accounts",
            "raw.users",
            "raw.subscriptions",
            "raw.billing",
            "raw.usage_weekly",
            "raw.support_tickets",
            "sim_hidden.account_latent_factors",
        ):
            cnt = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one()
            assert cnt > 0, f"Expected non-empty table {tbl}"

        overlaps = conn.execute(
            text(
                """
                SELECT COUNT(*)
                FROM raw.subscriptions a
                JOIN raw.subscriptions b
                  ON a.account_id = b.account_id
                 AND a.subscription_id < b.subscription_id
                 AND a.start_date < COALESCE(b.end_date, DATE '9999-12-31')
                 AND b.start_date < COALESCE(a.end_date, DATE '9999-12-31')
                """
            )
        ).scalar_one()
        assert overlaps == 0
