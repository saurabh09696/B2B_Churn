-- 02_serving_tables.sql
-- Delivery layer tables and single-source-of-truth view shared by FastAPI and Power BI.

CREATE TABLE IF NOT EXISTS serving.account_scores (
    account_id         VARCHAR(36)    NOT NULL,
    snapshot_date      DATE           NOT NULL,
    churn_probability  NUMERIC(8, 6)  NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    risk_tier          VARCHAR(10)    NOT NULL CHECK (risk_tier IN ('High', 'Medium', 'Low')),
    arr                NUMERIC(14, 2) NOT NULL CHECK (arr >= 0),
    expected_value     NUMERIC(14, 2) NOT NULL,
    top_drivers        JSONB          NOT NULL,
    model_version      VARCHAR(64)    NOT NULL,
    scored_at          TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    PRIMARY KEY (account_id, snapshot_date, model_version)
);

CREATE INDEX IF NOT EXISTS idx_serving_account_scores_ev
    ON serving.account_scores(snapshot_date, model_version, expected_value DESC);

-- Single source of truth ensuring API and Power BI always return identical scores.
CREATE OR REPLACE VIEW serving.v_latest_account_scores AS
WITH latest AS (
    SELECT snapshot_date, model_version
    FROM serving.account_scores
    ORDER BY snapshot_date DESC, scored_at DESC
    LIMIT 1
)
SELECT s.*
FROM serving.account_scores s
JOIN latest l
  ON s.snapshot_date = l.snapshot_date
 AND s.model_version = l.model_version;

-- Phase 2 experiment assignment & outcome log.
CREATE TABLE IF NOT EXISTS serving.retention_actions (
    account_id    VARCHAR(36)  NOT NULL,
    assigned_at   TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    group_name    VARCHAR(16)  NOT NULL CHECK (group_name IN ('treatment', 'control')),
    offer         VARCHAR(128) NOT NULL,
    outcome       SMALLINT     CHECK (outcome IS NULL OR outcome IN (0, 1)),
    PRIMARY KEY (account_id, offer)
);
