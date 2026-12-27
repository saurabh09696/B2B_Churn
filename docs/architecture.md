# System Architecture — B2B Churn & Retention Analytics

## 1. High-Level Flow

```mermaid
flowchart TD
    CFG["configs/base.yaml & .env"] --> GEN["data_generator/ (seeded, immutable ledger)"]
    GEN -->|"6 operational tables"| RAW[("PostgreSQL: raw.*")]
    GEN -->|"latent risk (isolated!)"| HID[("PostgreSQL: sim_hidden.*")]

    RAW --> STG["dbt staging/ (6 stg_* views + quality tests)"]
    STG --> MART["dbt marts/ (fct_account_monthly_features, dim_accounts)"]
    MART --> MARTS[("PostgreSQL: marts.*")]

    MARTS --> EDA["notebooks/01_eda_and_sanity_checks.ipynb"]
    MARTS --> TRN["src/churn/train.py (uncalibrated Val rule -> calibrate winner)"]
    TRN --> MLF["MLflow SQLite (mlflow.db)"]
    TRN --> BND["artifacts/models/<version>.joblib"]

    MARTS --> SCR["src/churn/score.py (+ explain.py + decide.py)"]
    BND --> SCR
    SCR --> SRV[("PostgreSQL: serving.account_scores")]
    SRV --> VIEW[("serving.v_latest_account_scores")]

    VIEW --> API["api/main.py (FastAPI + Pydantic v2)"]
    VIEW --> DASH["dashboard/build_dashboard.py -> dashboard.html"]
    VIEW -.-> PBI["Power BI Desktop (POWER_BI_SPEC.md)"]
```

## 2. Multi-Schema PostgreSQL Layout (ADR 0001)

| Schema | Purpose | Allowed Readers | Allowed Writers |
| :--- | :--- | :--- | :--- |
| `raw` | 6 operational B2B SaaS tables with PK/FK/`CHECK` constraints | `dbt`, leakage tests | `data_generator/loader.py` |
| `staging` | 6 cleaned dbt views + source quality tests | `dbt marts` | `dbt` |
| `marts` | `fct_account_monthly_features` (`60,279` rows) & `dim_accounts` (`5,000` rows) | EDA, `train.py`, `score.py`, dashboard | `dbt` |
| `serving` | `account_scores`, `retention_actions`, **`v_latest_account_scores`** | FastAPI, HTML dashboard, Power BI | `score.py`, Phase 2 `experiment.py` |
| `sim_hidden` | Latent churn risk & Phase 2 true treatment effects | **Phase 2 audit only** (`uplift.py`) | `data_generator/loader.py` |

## 3. Core Engineering Safeguards

1. **Single source of truth:** FastAPI (`api/repository.py`), the HTML BI dashboard (`dashboard/build_dashboard.py`), and the Power BI spec (`dashboard/POWER_BI_SPEC.md`) all read **`serving.v_latest_account_scores`**. Automated parity tests (`tests/integration/test_api_db_parity.py`, `tests/integration/test_dashboard_html_parity.py`) confirm identical scores.
2. **Separation enforcement:** Static guard `tests/leakage/test_no_hidden_var_access.py` blocks `sim_hidden`, `latent_risk`, `segment_archetype`, and `true_cate_churn_delta` from `dbt/`, `api/`, and Phase 1 `src/churn/`.
3. **Point-in-time & immutability:**
   - Complete usage weeks only (`week_start > s - 91 AND week_start <= s - 7`).
   - Tickets resolved after snapshot `s` count as open on `s`.
   - `raw.subscriptions` emits a **new immutable row per renewal period** (regression-tested by `tests/leakage/test_no_renewal_date_leakage.py`).
   - Rolled-back mutation tests (`tests/leakage/test_point_in_time_sql.py`) prove future tickets, invoices, payments, and usage never alter past snapshots, and verify day `0 / 1 / 90 / 91` label boundaries.
4. **Dual-runtime PostgreSQL compatibility:**
   - Local Windows dev: **PostgreSQL 18.4** (`.env` credentials, never committed).
   - Docker Compose & GitHub Actions CI: **PostgreSQL 16**.
   - All DDL and dbt SQL are written strictly compatible with both PG 16 and PG 18.
