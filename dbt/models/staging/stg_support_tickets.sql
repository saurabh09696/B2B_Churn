SELECT
    ticket_id,
    account_id,
    opened_at::date AS opened_at,
    resolved_at::date AS resolved_at,
    priority
FROM {{ source('raw', 'support_tickets') }}
