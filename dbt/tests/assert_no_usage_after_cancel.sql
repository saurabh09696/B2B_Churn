-- Fails if any usage event occurs after the owning account's cancelled_at date.
WITH cancelled AS (
    SELECT account_id, MIN(cancelled_at) AS cancelled_at
    FROM {{ ref('stg_subscriptions') }}
    WHERE cancelled_at IS NOT NULL
    GROUP BY account_id
)
SELECT w.user_id, w.week_start, c.cancelled_at
FROM {{ ref('stg_usage_weekly') }} AS w
JOIN {{ ref('stg_users') }} AS u
    USING (user_id)
JOIN cancelled AS c
    ON c.account_id = u.account_id
WHERE w.week_start > c.cancelled_at
