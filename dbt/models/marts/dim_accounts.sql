-- Account dimension table for Power BI joins and portfolio context.
-- Uses latest subscription period per account; NEVER exposes cancelled_at or sim_hidden fields.

WITH latest_sub AS (
    SELECT DISTINCT ON (account_id)
        account_id,
        plan AS current_plan,
        seats AS current_seats,
        mrr AS current_mrr,
        (mrr * 12)::numeric(14, 2) AS current_arr,
        renewal_date AS next_renewal_date
    FROM {{ ref('stg_subscriptions') }}
    ORDER BY account_id, start_date DESC, subscription_id DESC
)

SELECT
    a.account_id,
    COALESCE(a.industry, 'unknown') AS industry,
    a.company_size,
    a.signup_date,
    ls.current_plan,
    ls.current_seats,
    ls.current_mrr,
    ls.current_arr,
    ls.next_renewal_date
FROM {{ ref('stg_accounts') }} AS a
LEFT JOIN latest_sub AS ls
    USING (account_id)
