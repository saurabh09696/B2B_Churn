# ADR 0001: Tech Stack, Database Schemas, and Scope Decisions

- **Date:** 2026-12-25
- **Status:** Accepted

## Context

The project implements *B2B Churn & Retention Analytics: Project Documentation v1.0* on a Windows development machine that has Python 3.12.10 and PostgreSQL 18 installed locally, without Docker Desktop installed yet.

## Decisions

1. **PostgreSQL runtime:** Use local PostgreSQL 18 for local development, while keeping `docker-compose.yml` and GitHub Actions CI pinned to PostgreSQL 16 to match the spec.
2. **Multi-schema database layout:** Create five schemas:
   - `raw`: 6 operational source tables loaded by `data_generator/`.
   - `staging`: dbt staging views with source quality checks.
   - `marts`: dbt point-in-time feature table (`fct_account_monthly_features`) and `dim_accounts`.
   - `serving`: `account_scores`, `retention_actions`, and `v_latest_account_scores` (single source of truth for FastAPI and Power BI).
   - `sim_hidden`: isolated latent churn factors and Phase 2 ground-truth treatment effects. Strictly forbidden in dbt, modeling, and API code.
3. **Engineering scaffold:** Include `pyproject.toml` (src layout + pytest + ruff), `configs/base.yaml` (single source of truth for non-secret settings), `scripts/*.ps1` (Windows automation), and `requirements-dev.txt` (keeps PDF-verified `requirements.txt` untouched).
4. **Scope discipline:** Exclude `Dockerfile` and custom Streamlit/HTML preview apps in M0 to avoid scope growth. Power BI Desktop delivery is documented via `dashboard/POWER_BI_SPEC.md`.
5. **Milestone-by-milestone approval:** Stop after each milestone (M0–M7), present verification evidence, and get explicit user approval before starting the next milestone.

## Consequences

- Strict separation between synthetic ground truth and ML features is enforced structurally and verified by an automated static guard test.
- Local dev works immediately without installing Docker Desktop, though SQL must stay compatible with both PostgreSQL 16 (CI) and PostgreSQL 18 (local).
- Every non-secret constant is centralized in `configs/base.yaml`.
