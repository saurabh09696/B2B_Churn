SELECT
    user_id,
    account_id,
    created_at::date AS created_at,
    deactivated_at::date AS deactivated_at
FROM {{ source('raw', 'users') }}
