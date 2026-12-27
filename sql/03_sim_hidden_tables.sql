-- 03_sim_hidden_tables.sql
-- STRICTLY ISOLATED synthetic simulation ground truth.
-- No dbt model, feature pipeline, training script, scoring job, or API endpoint may read this schema.
-- Used ONLY by Phase 2 uplift evaluation audits to compare estimated CATE vs true effect.

CREATE TABLE IF NOT EXISTS sim_hidden.account_latent_factors (
    account_id        VARCHAR(36)     PRIMARY KEY,
    latent_risk       NUMERIC(8, 6)   NOT NULL,      -- Unobserved churn propensity modifier
    segment_archetype VARCHAR(32)     NOT NULL,      -- Hidden customer segment for realism
    seed              INTEGER         NOT NULL,
    generated_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sim_hidden.true_treatment_effects (
    account_id             VARCHAR(36)   PRIMARY KEY,
    offer                  VARCHAR(128)  NOT NULL,
    true_cate_churn_delta  NUMERIC(8, 6) NOT NULL,   -- Negative = reduces churn probability
    seed                   INTEGER       NOT NULL,
    generated_at           TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);
