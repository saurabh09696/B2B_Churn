-- Fails if any invoice due_date falls after the account's cancelled_at date,
-- or if any invoice amount is negative.
WITH cancelled AS (
    SELECT account_id, MIN(cancelled_at) AS cancelled_at
    FROM {{ ref('stg_subscriptions') }}
    WHERE cancelled_at IS NOT NULL
    GROUP BY account_id
)
SELECT b.invoice_id, b.account_id, b.due_date, b.amount, c.cancelled_at
FROM {{ ref('stg_billing') }} AS b
LEFT JOIN cancelled AS c
    USING (account_id)
WHERE b.amount < 0
   OR (c.cancelled_at IS NOT NULL AND b.due_date > c.cancelled_at)
