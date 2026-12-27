-- Fails if any support ticket has resolved_at before opened_at.
SELECT ticket_id, opened_at, resolved_at
FROM {{ ref('stg_support_tickets') }}
WHERE resolved_at IS NOT NULL
  AND resolved_at < opened_at
