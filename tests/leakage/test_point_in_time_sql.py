"""Mutation-based point-in-time leakage & label-boundary tests on PostgreSQL.

Every test runs inside a transaction that is ALWAYS rolled back, so it never alters real data.
Auto-skips cleanly if DB_PASSWORD is not configured in .env yet.
"""

from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy import text

from churn.db import create_db_engine
from churn.settings import get_env_settings

# Standalone feature query matching dbt/models/marts/fct_account_monthly_features.sql
# for a single account and single snapshot date.
SINGLE_SNAPSHOT_SQL = text(
    """
    WITH snap AS (SELECT CAST(:snap AS date) AS s),
    active AS (
        SELECT
            a.account_id, a.industry, a.company_size, snap.s,
            (snap.s - a.signup_date)::int AS account_age_days,
            sub.seats, (sub.mrr * 12)::numeric(14, 2) AS arr,
            (sub.renewal_date - snap.s)::int AS days_to_renewal
        FROM snap
        JOIN raw.accounts a ON a.signup_date <= snap.s
        JOIN raw.subscriptions sub
          ON sub.account_id = a.account_id
         AND sub.start_date <= snap.s
         AND (sub.end_date IS NULL OR sub.end_date > snap.s)
         AND (sub.cancelled_at IS NULL OR sub.cancelled_at > snap.s)
        WHERE a.account_id = :aid
    ),
    usage AS (
        SELECT
            u.account_id, snap.s,
            COUNT(DISTINCT u.user_id) FILTER (
                WHERE w.week_start > snap.s - 35 AND w.events > 0
            ) AS active_users_4w,
            SUM(w.events) FILTER (WHERE w.week_start > snap.s - 35) / 4.0 AS recent,
            SUM(w.events) FILTER (WHERE w.week_start <= snap.s - 35) / 8.0 AS prior
        FROM snap
        JOIN raw.usage_weekly w
          ON w.week_start > snap.s - 91 AND w.week_start <= snap.s - 7
        JOIN raw.users u ON u.user_id = w.user_id
        WHERE u.account_id = :aid
        GROUP BY u.account_id, snap.s
    ),
    bills AS (
        SELECT
            b.account_id, snap.s,
            COUNT(*) FILTER (WHERE b.paid_date IS NULL OR b.paid_date > b.due_date) AS late_90d
        FROM raw.billing b
        JOIN snap ON b.due_date >= snap.s - 90 AND b.due_date < snap.s
        WHERE b.account_id = :aid
        GROUP BY b.account_id, snap.s
    ),
    tickets AS (
        SELECT
            t.account_id, snap.s,
            COUNT(*) FILTER (WHERE t.opened_at > snap.s - 90) AS tickets_90d,
            COUNT(*) FILTER (WHERE t.resolved_at IS NULL OR t.resolved_at > snap.s) AS open_tickets
        FROM raw.support_tickets t
        JOIN snap ON t.opened_at <= snap.s
        WHERE t.account_id = :aid
        GROUP BY t.account_id, snap.s
    )
    SELECT
        act.account_id,
        COALESCE(usage.active_users_4w, 0)::numeric / NULLIF(act.seats, 0) AS seat_util,
        usage.recent / NULLIF(usage.prior, 0) AS usage_ratio,
        COALESCE(bills.late_90d, 0) AS late_invoices_90d,
        COALESCE(tickets.tickets_90d, 0) AS tickets_90d,
        COALESCE(tickets.open_tickets, 0) AS open_tickets,
        EXISTS (
            SELECT 1 FROM raw.subscriptions c
            WHERE c.account_id = act.account_id
              AND c.cancelled_at > act.s
              AND c.cancelled_at <= act.s + 90
        )::int AS churned_next_90d
    FROM active act
    LEFT JOIN usage USING (account_id, s)
    LEFT JOIN bills USING (account_id, s)
    LEFT JOIN tickets USING (account_id, s)
    """
)


def _get_engine_or_skip():
    env = get_env_settings()
    if not env.db_password.get_secret_value():
        pytest.skip("DB_PASSWORD not configured in .env yet.")
    return create_db_engine(env)


@pytest.mark.leakage
def test_future_ticket_invoice_and_usage_do_not_leak() -> None:
    engine = _get_engine_or_skip()
    snap = date(2025, 3, 31)
    aid = "TEST-LEAK-001"
    uid = "TEST-USR-001"

    with engine.connect() as conn:
        trans = conn.begin()
        try:
            conn.execute(
                text(
                    "INSERT INTO raw.accounts (account_id, industry, company_size, signup_date) "
                    "VALUES (:aid, 'fintech', 'smb', DATE '2024-01-01')"
                ),
                {"aid": aid},
            )
            conn.execute(
                text(
                    "INSERT INTO raw.users (user_id, account_id, created_at) "
                    "VALUES (:uid, :aid, DATE '2024-01-01')"
                ),
                {"uid": uid, "aid": aid},
            )
            conn.execute(
                text(
                    "INSERT INTO raw.subscriptions "
                    "(subscription_id, account_id, plan, seats, mrr, start_date, renewal_date) "
                    "VALUES ('TEST-SUB-001', :aid, 'growth', 10, 50000, "
                    "DATE '2024-01-01', DATE '2025-12-31')"
                ),
                {"aid": aid},
            )
            # Baseline ticket open on snapshot; baseline late invoice due before snapshot.
            conn.execute(
                text(
                    "INSERT INTO raw.support_tickets "
                    "(ticket_id, account_id, opened_at, resolved_at, priority) "
                    "VALUES ('TEST-TKT-001', :aid, DATE '2025-03-10', NULL, 'high')"
                ),
                {"aid": aid},
            )
            conn.execute(
                text(
                    "INSERT INTO raw.billing (invoice_id, account_id, due_date, paid_date, amount) "
                    "VALUES ('TEST-INV-001', :aid, DATE '2025-03-15', NULL, 50000)"
                ),
                {"aid": aid},
            )
            conn.execute(
                text(
                    "INSERT INTO raw.usage_weekly (user_id, week_start, events) "
                    "VALUES (:uid, DATE '2025-03-17', 20), (:uid, DATE '2025-02-10', 20)"
                ),
                {"uid": uid},
            )

            before = conn.execute(SINGLE_SNAPSHOT_SQL, {"aid": aid, "snap": snap}).mappings().one()

            # Mutate the FUTURE: close ticket after snap, pay late invoice after snap,
            # add future ticket, future invoice, and future usage week.
            conn.execute(
                text(
                    "UPDATE raw.support_tickets SET resolved_at = DATE '2025-04-10' "
                    "WHERE ticket_id = 'TEST-TKT-001'"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO raw.support_tickets (ticket_id, account_id, opened_at, priority) "
                    "VALUES ('TEST-TKT-FUT', :aid, DATE '2025-04-05', 'urgent')"
                ),
                {"aid": aid},
            )
            conn.execute(
                text(
                    "UPDATE raw.billing SET paid_date = DATE '2025-04-20' "
                    "WHERE invoice_id = 'TEST-INV-001'"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO raw.billing (invoice_id, account_id, due_date, paid_date, amount) "
                    "VALUES ('TEST-INV-FUT', :aid, DATE '2025-04-15', NULL, 50000)"
                ),
                {"aid": aid},
            )
            conn.execute(
                text(
                    "INSERT INTO raw.usage_weekly (user_id, week_start, events) "
                    "VALUES (:uid, DATE '2025-03-31', 999), (:uid, DATE '2025-04-07', 999)"
                ),
                {"uid": uid},
            )

            after = conn.execute(SINGLE_SNAPSHOT_SQL, {"aid": aid, "snap": snap}).mappings().one()
            assert dict(before) == dict(after)
        finally:
            trans.rollback()


@pytest.mark.leakage
@pytest.mark.parametrize(
    ("cancel_date", "expected_rows", "expected_label"),
    [
        (date(2025, 3, 31), 0, None),  # Day 0: already churned on snapshot date -> excluded
        (date(2025, 4, 1), 1, 1),      # Day 1: positive label
        (date(2025, 6, 29), 1, 1),     # Day 90: positive label
        (date(2025, 6, 30), 1, 0),     # Day 91: outside 90-day horizon -> negative label
    ],
)
def test_label_window_boundaries(
    cancel_date: date,
    expected_rows: int,
    expected_label: int | None,
) -> None:
    engine = _get_engine_or_skip()
    snap = date(2025, 3, 31)
    aid = f"TEST-LBL-{cancel_date.isoformat()}"

    with engine.connect() as conn:
        trans = conn.begin()
        try:
            conn.execute(
                text(
                    "INSERT INTO raw.accounts (account_id, industry, company_size, signup_date) "
                    "VALUES (:aid, 'fintech', 'startup', DATE '2024-01-01')"
                ),
                {"aid": aid},
            )
            conn.execute(
                text(
                    "INSERT INTO raw.subscriptions "
                    "(subscription_id, account_id, plan, seats, mrr, start_date, "
                    "end_date, renewal_date, cancelled_at) "
                    "VALUES (:sid, :aid, 'starter', 5, 15000, DATE '2024-01-01', "
                    ":cdate, DATE '2025-12-31', :cdate)"
                ),
                {"sid": f"SUB-{aid}", "aid": aid, "cdate": cancel_date},
            )
            rows = conn.execute(SINGLE_SNAPSHOT_SQL, {"aid": aid, "snap": snap}).mappings().all()
            assert len(rows) == expected_rows
            if expected_rows == 1:
                assert rows[0]["churned_next_90d"] == expected_label
        finally:
            trans.rollback()
