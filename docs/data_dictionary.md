# Data Dictionary — B2B Churn & Retention Analytics

> All tables contain **synthetic data** generated from a fixed seed (`configs/base.yaml` → `random_seed: 42`). Event window: **Jan 2024 – Dec 2025**. Usable month-end snapshots: **Mar 2024 – Sep 2025** (19 months; label looks forward 90 days into Oct–Dec 2025).

---

## Schema: `raw` (Operational Source Tables)

### `raw.accounts` — *Grain: 1 row per company*
| Column | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `account_id` | `VARCHAR(36)` PK | No | Deterministic ID (`ACC-00001`…) |
| `industry` | `VARCHAR(64)` | **Yes** | Realistic ~5% CRM missingness defect |
| `company_size` | `VARCHAR(32)` | No | `startup`, `smb`, `mid_market`, `enterprise` |
| `signup_date` | `DATE` | No | Includes ~45% pre-2024 cohorts so early 2024 snapshots have ≥91d history |

### `raw.users` — *Grain: 1 row per seat user*
| Column | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `user_id` | `VARCHAR(36)` PK | No | Deterministic ID (`USR-000001`…) |
| `account_id` | `VARCHAR(36)` FK | No | References `raw.accounts(account_id)` |
| `created_at` | `DATE` | No | User creation date |
| `deactivated_at` | `DATE` | Yes | `>= created_at` when present; set on account churn |

### `raw.subscriptions` — *Grain: 1 row per immutable subscription period*
| Column | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `subscription_id` | `VARCHAR(36)` PK | No | Deterministic ID (`SUB-000001`…) |
| `account_id` | `VARCHAR(36)` FK | No | References `raw.accounts(account_id)` |
| `plan` | `VARCHAR(32)` | No | `starter`, `growth`, `pro`, `enterprise` |
| `seats` | `INTEGER` | No | `> 0` |
| `mrr` | `NUMERIC(12,2)` | No | Monthly recurring revenue in INR (`>= 0`) |
| `start_date` | `DATE` | No | Start of this subscription period |
| `end_date` | `DATE` | Yes | When this period stopped applying (plan change, renewal rollover, or churn) |
| `renewal_date` | `DATE` | No | Scheduled end of **this** immutable period (never overwritten forward) |
| `cancelled_at` | `DATE` | Yes | Account departure date — **label & active filter ONLY; never a feature** |

### `raw.billing` — *Grain: 1 row per invoice*
| Column | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `invoice_id` | `VARCHAR(36)` PK | No | Deterministic ID (`INV-0000001`…) |
| `account_id` | `VARCHAR(36)` FK | No | References `raw.accounts(account_id)` |
| `due_date` | `DATE` | No | Never created after `cancelled_at` |
| `paid_date` | `DATE` | Yes | `NULL` = still unpaid |
| `amount` | `NUMERIC(12,2)` | No | `>= 0` (INR) |

### `raw.usage_weekly` — *Grain: 1 row per user per Monday*
| Column | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `user_id` | `VARCHAR(36)` PK/FK | No | References `raw.users(user_id)` |
| `week_start` | `DATE` PK | No | Always Monday (`ISODOW = 1`); never created after `cancelled_at` |
| `events` | `INTEGER` | No | `>= 0` |

### `raw.support_tickets` — *Grain: 1 row per ticket*
| Column | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `ticket_id` | `VARCHAR(36)` PK | No | Deterministic ID (`TKT-0000001`…) |
| `account_id` | `VARCHAR(36)` FK | No | References `raw.accounts(account_id)` |
| `opened_at` | `DATE` | No | Never created after `cancelled_at` |
| `resolved_at` | `DATE` | Yes | `>= opened_at` when present; ~12% delayed closure defect |
| `priority` | `VARCHAR(16)` | No | `low`, `medium`, `high`, `urgent` |

---

## Schema: `marts` (dbt Outputs)

### `marts.fct_account_monthly_features` — *Grain: 1 row per active account per month-end*
| Column | Type | Notes |
| :--- | :--- | :--- |
| `account_id`, `snapshot_date` | Key | Composite grain (enforced unique by `assert_feature_grain_and_bounds.sql`) |
| `industry`, `company_size` | Categorical | Account context (`industry` nullable) |
| `account_age_days` | `INTEGER` | `snapshot_date - signup_date` |
| `is_usage_history_complete` | `BOOLEAN` | `account_age_days >= 91` (flags accounts with unreliable `usage_ratio`) |
| `arr` | `NUMERIC(14,2)` | `mrr * 12` (INR) |
| `days_to_renewal` | `INTEGER` | `renewal_date - snapshot_date` |
| `seat_utilization` | `NUMERIC(10,6)` | `active_users_4w / seats` |
| `usage_ratio` | `NUMERIC(12,6)` | `weekly_events_recent_4w / weekly_events_prior_8w` (`NULL` if prior=0) |
| `late_invoices_90d` | `INTEGER` | Invoices due in `[s-90, s)` unpaid or paid late |
| `tickets_90d`, `open_tickets` | `INTEGER` | Opened in `(s-90, s]` and unresolved as of `s` |
| `churned_next_90d` | `INTEGER` | Target label: `1` if `s < cancelled_at <= s + 90`, else `0` |

### `marts.dim_accounts` — *Grain: 1 row per account*
Provides `account_id`, `industry` (`'unknown'` if missing), `company_size`, `signup_date`, `current_plan`, `current_seats`, `current_mrr`, `current_arr`, `next_renewal_date` for BI joins.

---

## Schema: `serving` (Delivery & Experiment Layer)

### `serving.account_scores` — *PK: `(account_id, snapshot_date, model_version)`*
| Column | Type | Notes |
| :--- | :--- | :--- |
| `account_id`, `snapshot_date`, `model_version` | PK | Identifies exact scoring run |
| `churn_probability` | `NUMERIC(8,6)` | Calibrated probability in `[0, 1]` |
| `risk_tier` | `VARCHAR(10)` | `High`, `Medium`, `Low` (thresholds locked on Validation `Feb 2025`) |
| `arr`, `expected_value` | `NUMERIC(14,2)` | INR; `EV = P(churn) * ARR * save_rate - action_cost` |
| `top_drivers` | `JSONB` | Top 3 pre-calibration model-score drivers (tagged `model_score_driver_not_causal`) |
| `scored_at` | `TIMESTAMPTZ` | Timestamp written by `churn.score` |

### `serving.v_latest_account_scores` — *View*
Filters `serving.account_scores` to the single latest `(snapshot_date, scored_at, model_version)` — read identically by FastAPI, HTML BI dashboard, and Power BI Desktop.

### `serving.retention_actions` — *Phase 2, PK: `(account_id, offer)`*
Columns: `account_id`, `assigned_at`, `group_name` (`treatment` / `control`), `offer`, `outcome` (`0` / `1` / `NULL`).

---

## Schema: `sim_hidden` (STRICTLY ISOLATED Synthetic Truth)

- **`sim_hidden.account_latent_factors`**: `account_id`, `latent_risk`, `segment_archetype`, `seed`, `generated_at`.
- **`sim_hidden.true_treatment_effects`** *(Phase 2)*: `account_id`, `offer`, `true_cate_churn_delta`, `seed`, `generated_at`.
- **Forbidden** in `dbt/`, `api/`, and Phase 1 `src/churn/` (enforced by automated test).
