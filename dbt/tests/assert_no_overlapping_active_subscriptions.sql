-- Fails if any account has two overlapping active subscription intervals.
SELECT
    a.account_id,
    a.subscription_id AS sub_a,
    b.subscription_id AS sub_b
FROM {{ ref('stg_subscriptions') }} AS a
JOIN {{ ref('stg_subscriptions') }} AS b
    ON a.account_id = b.account_id
   AND a.subscription_id < b.subscription_id
   AND a.start_date < COALESCE(b.end_date, DATE '9999-12-31')
   AND b.start_date < COALESCE(a.end_date, DATE '9999-12-31')
