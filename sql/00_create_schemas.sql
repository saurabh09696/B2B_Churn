-- 00_create_schemas.sql
-- Idempotent multi-schema layout (ADR 0001).
-- Compatible with both PostgreSQL 16 (CI/Docker) and PostgreSQL 18 (local dev).

CREATE SCHEMA IF NOT EXISTS raw;         -- Operational source tables loaded by data_generator/
CREATE SCHEMA IF NOT EXISTS staging;     -- dbt staging views & source quality tests
CREATE SCHEMA IF NOT EXISTS marts;       -- dbt point-in-time feature table & dimensions
CREATE SCHEMA IF NOT EXISTS serving;     -- account_scores, retention_actions, v_latest_account_scores
CREATE SCHEMA IF NOT EXISTS sim_hidden;  -- Strictly isolated synthetic truth (NEVER read by dbt/ML/API)
