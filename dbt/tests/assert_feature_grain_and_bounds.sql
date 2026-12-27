-- Fails if the feature table contains duplicate (account_id, snapshot_date) rows
-- or negative values for non-negative features.
WITH dupes AS (
    SELECT account_id, snapshot_date, COUNT(*) AS cnt
    FROM {{ ref('fct_account_monthly_features') }}
    GROUP BY account_id, snapshot_date
    HAVING COUNT(*) > 1
)
SELECT
    account_id,
    snapshot_date,
    'duplicate_grain' AS issue
FROM dupes
UNION ALL
SELECT
    account_id,
    snapshot_date,
    'invalid_feature_value' AS issue
FROM {{ ref('fct_account_monthly_features') }}
WHERE arr < 0
   OR account_age_days < 0
   OR seat_utilization < 0
   OR late_invoices_90d < 0
   OR tickets_90d < 0
   OR open_tickets < 0
