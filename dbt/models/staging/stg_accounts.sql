SELECT
    account_id,
    NULLIF(TRIM(industry), '') AS industry,
    company_size,
    signup_date::date AS signup_date
FROM {{ source('raw', 'accounts') }}
