SELECT
    subscription_id,
    account_id,
    plan,
    seats::integer AS seats,
    mrr::numeric(12, 2) AS mrr,
    start_date::date AS start_date,
    end_date::date AS end_date,
    renewal_date::date AS renewal_date,
    cancelled_at::date AS cancelled_at
FROM {{ source('raw', 'subscriptions') }}
