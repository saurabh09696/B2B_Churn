# Power BI Desktop Dashboard Specification

> **Single Source of Truth Guarantee:** Power BI Desktop reads **`serving.v_latest_account_scores`** — the exact same PostgreSQL view read by FastAPI (`api/repository.py`). Do **not** point Power BI at `serving.account_scores` directly without filtering `(snapshot_date, model_version)`, or the dashboard and API could drift when multiple model versions exist.

> **Honesty & Caveat Banner (show on every page footer):**
> *"Synthetic B2B SaaS data. Model drivers explain the pre-calibration score (not causation). Phase 1 `save_rate` is an explicit assumption until Phase 2 A/B testing."*

---

## 1. Connecting Power BI Desktop (Windows) to PostgreSQL 18

1. Open **Power BI Desktop** → **Get Data → Database → PostgreSQL database**.
2. Enter:
   - **Server:** `localhost:5432`
   - **Database:** `churn`
   - **Data Connectivity mode:** `Import` (recommended for monthly batch scoring & fast sliders)
3. Enter your local `churn` database credentials (never commit credentials or export `.pbix` with embedded passwords).
4. Select **only** these two objects:
   - **`serving.v_latest_account_scores`** (primary fact/score table — `3,287` rows on `2025-09-30`, `model_version = churn-v2`)
   - **`marts.dim_accounts`** (account context dimension — `5,000` rows: `industry`, `company_size`, `current_plan`, `current_seats`, `signup_date`)

### Canonical SQL Query (Exact Parity With FastAPI)
If using **Advanced options → SQL statement** in Power BI:
```sql
SELECT
    account_id,
    snapshot_date,
    churn_probability::float AS churn_probability,
    risk_tier,
    arr::float AS arr,
    expected_value::float AS expected_value,
    top_drivers::text AS top_drivers_json,
    model_version,
    scored_at
FROM serving.v_latest_account_scores
ORDER BY expected_value DESC, churn_probability DESC, account_id ASC;
```

### Data Model Relationship
- `serving.v_latest_account_scores[account_id]` **Many-to-One (`* : 1`)** → `marts.dim_accounts[account_id]` (Cross-filter direction: Single).

### Power Query JSON Parsing for `top_drivers`
In Power Query Editor:
1. Duplicate `top_drivers_json` → rename to `top_drivers_list`.
2. **Transform → Parse → JSON** → expand records to extract `driver_1_feature`, `driver_1_impact`, `driver_1_direction` (and repeat for drivers 2 & 3), keeping the raw JSON available for drill-through inspection.

---

## 2. What-If Parameters (For Page 4 ROI Simulator)

Create three **Modeling → New parameter → Numeric range** sliders:
| Parameter Name | Min | Max | Increment | Default |
| :--- | ---: | ---: | ---: | ---: |
| `Save Rate` | `0.05` | `0.60` | `0.05` | **`0.25`** *(Phase 1 assumption)* |
| `Action Cost (INR)` | `1000` | `50000` | `1000` | **`10000`** |
| `Team Capacity` | `25` | `500` | `25` | **`200`** |

---

## 3. Core DAX Measures

```dax
Total Accounts = COUNTROWS('serving v_latest_account_scores')

Total ARR at Risk =
SUMX(
    'serving v_latest_account_scores',
    'serving v_latest_account_scores'[churn_probability] * 'serving v_latest_account_scores'[arr]
)

High Risk Accounts =
CALCULATE(
    [Total Accounts],
    'serving v_latest_account_scores'[risk_tier] = "High"
)

Simulated Account EV =
('serving v_latest_account_scores'[churn_probability]
 * 'serving v_latest_account_scores'[arr]
 * 'Save Rate'[Save Rate Value])
 - 'Action Cost (INR)'[Action Cost (INR) Value]

Account EV Rank =
RANKX(
    ALL('serving v_latest_account_scores'),
    CALCULATE(SUMX('serving v_latest_account_scores', [Simulated Account EV])),
    ,
    DESC,
    DENSE
)

Total Net Expected Value (Top Capacity) =
SUMX(
    FILTER(
        'serving v_latest_account_scores',
        [Account EV Rank] <= 'Team Capacity'[Team Capacity Value]
            && [Simulated Account EV] > 0
    ),
    [Simulated Account EV]
)
```

---

## 4. Required 4 Dashboard Pages

1. **Portfolio Overview**
   - KPI Cards: `Total Accounts`, `High Risk Accounts`, `Total ARR at Risk`, `Latest Snapshot Date`, `Model Version`.
   - Charts: ARR at Risk by `risk_tier` (donut/bar), ARR at Risk by `industry` and `company_size` (stacked bar), Calibration disclaimer note.
2. **Ranked Account List**
   - Table sorted descending by `expected_value` (`account_id`, `company_size`, `industry`, `arr`, `churn_probability`, `risk_tier`, `expected_value`, `driver_1_feature`, `model_version`).
   - Slicers: `risk_tier`, `industry`, `company_size`.
   - **Parity check:** Pick the top account (`ACC-04134` on `churn-v2`) and verify its `churn_probability` and `expected_value` match `GET /accounts/ACC-04134/risk` to 6 decimals.
3. **Model Score Drivers**
   - Horizontal bar chart of top driver frequency across `High` risk accounts (`num__seat_utilization`, `num__late_invoices_90d`, `num__open_tickets`, `num__usage_ratio`).
   - Explicit warning card: *"Drivers explain the pre-calibration model score and do NOT prove causation."*
4. **ROI Simulator**
   - Slicers/Sliders: `Save Rate`, `Action Cost (INR)`, `Team Capacity`.
   - Cards: `Total Net Expected Value (Top Capacity)`, `Positive-EV Accounts Targeted`, `Total Campaign Cost`.
   - Chart: Cumulative Net EV curve vs. number of contacted accounts (highlights breakeven & capacity cap).
   - Label `Save Rate` clearly as **"Phase 1 Assumption (replace with Phase 2 uplift estimate)"**.
   - **Required Calibration Warning Banner (top of Page 4):**
     > *"Right-tail over-prediction warning (`churn-v2`, Jun–Sep 2025 test set): While overall monthly calibration is tight (`−1.85%` to `+0.91%`), predicted churn probabilities in the **Top-100 accounts** exceed actual churn rates by **`+7.6` to `+11.9` percentage points** (`2025-06`: `27.9%` vs `16.0%`; `2025-07`: `23.0%` vs `14.0%`; `2025-08`: `23.1%` vs `15.0%`; `2025-09`: `28.6%` vs `21.0%`). Treat top-capacity Net EV as a **likely optimistic estimate**, not a guaranteed revenue forecast."*

---

## 5. Screenshots Checklist
After building the `.pbix` in Power BI Desktop, save screenshots into `dashboard/screenshots/`:
- `01_portfolio_overview.png`
- `02_ranked_account_list.png`
- `03_model_drivers.png`
- `04_roi_simulator.png`
