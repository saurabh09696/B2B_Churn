SELECT
    user_id,
    week_start::date AS week_start,
    events::integer AS events
FROM {{ source('raw', 'usage_weekly') }}
