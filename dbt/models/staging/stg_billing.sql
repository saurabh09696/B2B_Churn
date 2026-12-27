SELECT
    invoice_id,
    account_id,
    due_date::date AS due_date,
    paid_date::date AS paid_date,
    amount::numeric(12, 2) AS amount
FROM {{ source('raw', 'billing') }}
