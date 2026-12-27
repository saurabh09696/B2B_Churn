-- Core point-in-time feature table (1 row per active account per month-end snapshot).
-- Strictly mirrors project spec v1.0 (pp. 4-5) plus approved `is_usage_history_complete` flag.
-- NEVER references sim_hidden.* or uses cancelled_at as a feature.

WITH snap AS (
    {{ month_end_spine(var('snapshot_start'), var('snapshot_end')) }}
),

active AS (
    SELECT
        a.account_id,
        a.industry,
        a.company_size,
        snap.snapshot_date AS s,
        (snap.snapshot_date - a.signup_date)::integer AS account_age_days,
        sub.seats,
        (sub.mrr * 12)::numeric(14, 2) AS arr,
        (sub.renewal_date - snap.snapshot_date)::integer AS days_to_renewal
    FROM snap
    JOIN {{ ref('stg_accounts') }} AS a
        ON a.signup_date <= snap.snapshot_date
    JOIN {{ ref('stg_subscriptions') }} AS sub
        ON sub.account_id = a.account_id
       AND sub.start_date <= snap.snapshot_date
       AND (sub.end_date IS NULL OR sub.end_date > snap.snapshot_date)
       AND (sub.cancelled_at IS NULL OR sub.cancelled_at > snap.snapshot_date)
),

usage AS (
    SELECT
        u.account_id,
        snap.snapshot_date AS s,
        COUNT(DISTINCT u.user_id) FILTER (
            WHERE w.week_start > snap.snapshot_date - 35 AND w.events > 0
        ) AS active_users_4w,
        SUM(w.events) FILTER (
            WHERE w.week_start > snap.snapshot_date - 35
        ) / 4.0 AS weekly_events_recent,
        SUM(w.events) FILTER (
            WHERE w.week_start <= snap.snapshot_date - 35
        ) / 8.0 AS weekly_events_prior
    FROM snap
    JOIN {{ ref('stg_usage_weekly') }} AS w
        ON w.week_start > snap.snapshot_date - 91
       AND w.week_start <= snap.snapshot_date - 7
    JOIN {{ ref('stg_users') }} AS u
        ON u.user_id = w.user_id
    GROUP BY u.account_id, snap.snapshot_date
),

bills AS (
    SELECT
        b.account_id,
        snap.snapshot_date AS s,
        COUNT(*) FILTER (
            WHERE b.paid_date IS NULL OR b.paid_date > b.due_date
        ) AS late_invoices_90d
    FROM {{ ref('stg_billing') }} AS b
    JOIN snap
        ON b.due_date >= snap.snapshot_date - 90
       AND b.due_date < snap.snapshot_date
    GROUP BY b.account_id, snap.snapshot_date
),

tickets AS (
    SELECT
        t.account_id,
        snap.snapshot_date AS s,
        COUNT(*) FILTER (
            WHERE t.opened_at > snap.snapshot_date - 90
        ) AS tickets_90d,
        COUNT(*) FILTER (
            WHERE t.resolved_at IS NULL OR t.resolved_at > snap.snapshot_date
        ) AS open_tickets
    FROM {{ ref('stg_support_tickets') }} AS t
    JOIN snap
        ON t.opened_at <= snap.snapshot_date
    GROUP BY t.account_id, snap.snapshot_date
)

SELECT
    act.account_id,
    act.s AS snapshot_date,
    act.industry,
    act.company_size,
    act.account_age_days,
    (act.account_age_days >= {{ var('min_history_days_for_usage_ratio') }})
        AS is_usage_history_complete,
    act.arr,
    act.days_to_renewal,
    (COALESCE(usage.active_users_4w, 0)::numeric / NULLIF(act.seats, 0))::numeric(10, 6)
        AS seat_utilization,
    (usage.weekly_events_recent / NULLIF(usage.weekly_events_prior, 0))::numeric(12, 6)
        AS usage_ratio,
    COALESCE(bills.late_invoices_90d, 0)::integer AS late_invoices_90d,
    COALESCE(tickets.tickets_90d, 0)::integer AS tickets_90d,
    COALESCE(tickets.open_tickets, 0)::integer AS open_tickets,
    EXISTS (
        SELECT 1
        FROM {{ ref('stg_subscriptions') }} AS c
        WHERE c.account_id = act.account_id
          AND c.cancelled_at > act.s
          AND c.cancelled_at <= act.s + {{ var('horizon_days') }}
    )::integer AS churned_next_90d
FROM active AS act
LEFT JOIN usage
    USING (account_id, s)
LEFT JOIN bills
    USING (account_id, s)
LEFT JOIN tickets
    USING (account_id, s)
