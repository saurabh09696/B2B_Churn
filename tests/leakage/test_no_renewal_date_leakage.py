"""Regression test proving raw.subscriptions.renewal_date has NO future-overwrite leakage."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from churn.db import create_db_engine
from churn.settings import get_env_settings


@pytest.mark.leakage
def test_renewal_date_is_immutable_no_future_overwrite() -> None:
    env = get_env_settings()
    if not env.db_password.get_secret_value():
        pytest.skip("DB_PASSWORD not configured in .env yet.")

    engine = create_db_engine(env)
    with engine.connect() as conn:
        # 1. No active subscription snapshot may have days_to_renewal > 367
        #    (max renewal cycle is 12 months; >367 implies future overwrite!).
        max_dtr = conn.execute(
            text("SELECT MAX(days_to_renewal) FROM marts.fct_account_monthly_features")
        ).scalar_one()
        assert max_dtr is not None and max_dtr <= 367, (
            f"days_to_renewal reached {max_dtr} (>367 days) — indicates mutable renewal_date!"
        )

        # 2. On Validation (2025-02-28), non-churners must NOT have artificially distant
        #    renewal dates compared to future churners (real near-renewal signal is <= ~45 days,
        #    NOT +200 days of overwrite artifact).
        rows = (
            conn.execute(
                text(
                    """
                    SELECT churned_next_90d, AVG(days_to_renewal)::float AS avg_dtr
                    FROM marts.fct_account_monthly_features
                    WHERE snapshot_date = DATE '2025-02-28'
                    GROUP BY churned_next_90d
                    """
                )
            )
            .mappings()
            .all()
        )
        by_lbl = {int(r["churned_next_90d"]): r["avg_dtr"] for r in rows}
        if 0 in by_lbl and 1 in by_lbl:
            gap = abs(by_lbl[0] - by_lbl[1])
            assert gap < 60.0, (
                f"Suspicious renewal_date gap on 2025-02-28: "
                f"label=0 avg={by_lbl[0]:.1f}d vs label=1 avg={by_lbl[1]:.1f}d (gap={gap:.1f}d)"
            )
