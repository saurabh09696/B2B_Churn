# Model Card — B2B SaaS 90-Day Churn Prediction

## 1. Purpose
Predict the calibrated probability that an active B2B SaaS account will cancel or fail to renew within the next **90 days** as of a month-end snapshot, explain the main model score drivers, and feed expected-value retention ranking (`serving.account_scores`).

## 2. Honesty Statement (Synthetic Data)
All training, validation, calibration, and test records are **synthetic**, generated from a fixed random seed (`42`) in `data_generator/`. Model metrics demonstrate that the end-to-end engineering, point-in-time feature pipeline, calibration, explainability, and decision methodology function properly — **not** real-world accuracy at any specific company.

## 3. Data & Separation Guarantees
- **Source:** `marts.fct_account_monthly_features` built via dbt from 6 PostgreSQL `raw.*` operational tables (`accounts`, `users`, `subscriptions`, `billing`, `usage_weekly`, `support_tickets`).
- **Hidden variables excluded:** Unobserved latent churn risk (`sim_hidden.account_latent_factors`) and Phase 2 true treatment effects (`sim_hidden.true_treatment_effects`) are strictly blocked from dbt, modeling, and API code via automated tests (`tests/leakage/test_no_hidden_var_access.py`).
- **Leakage controls:** Complete usage weeks only (`week_start <= s - 7`), tickets resolved after snapshot count as open, `cancelled_at` creates the label and filters departed accounts only (never a feature), and `is_usage_history_complete` flags accounts younger than 91 days.

## 4. Time-Based Splits
| Split | Snapshot Window | Purpose |
| :--- | :--- | :--- |
| Train | Mar–Nov 2024 | Fit Logistic Regression & XGBoost pipelines |
| Validation | Feb 2025 | Select challenger hyperparameters, compare models, set risk tier thresholds |
| Calibration | Mar 2025 | Fit `CalibratedClassifierCV(FrozenEstimator(model))` |
| Test | Jun–Sep 2025 | Final untouched evaluation (run once with `--evaluate-test`) |

*Validation vs. Calibration overlap note:* `validation` (`2025-02-28`) and `calibration` (`2025-03-31`) use **strictly separate snapshot months** (enforced automatically by `splits.py`). Because each label looks forward 90 days, their *outcome* windows overlap by **59 days (`2025-04-01` → `2025-05-29`)** — an account cancelling in April–May 2025 counts as positive in both Feb 2025 (model/param selection) and Mar 2025 (calibration curve fit). Importantly, `train` ends `2024-11-30` (labels end `2025-02-28`, **0-day overlap** with all later splits) and `test` starts `2025-06-30` (labels start `2025-07-01`, **0-day overlap** with all earlier splits). Adding a 90-day gap between `validation` and `calibration` would cost 3 months of this 24-month dataset; the spec reserves the gap strictly for `train → val` and `cal → test`.

## 5. Candidate Models & Numeric Selection Rule (Config-Driven)
- **Baseline:** Logistic Regression inside scikit-learn `Pipeline` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`).
- **Challenger:** XGBoost (`xgboost==3.5.0`) with a small reproducible grid search on Validation (no resampling by default).
- **Numeric selection rule (`configs/base.yaml` → `modeling:`, evaluated on UNCALIBRATED Validation `Feb 2025` ONLY):**
  Choose **XGBoost** over **Logistic Regression** only if **both** conditions hold:
  1. `xgb_val_uncal_pr_auc - lr_val_uncal_pr_auc >= +0.01`
  2. `xgb_val_uncal_brier  - lr_val_uncal_brier  <=  0.00` (no Brier score degradation)
  Otherwise keep the simpler **Logistic Regression** baseline.
- **Calibration:** Applied **only to the winning model** on `Calibration` (`Mar 2025`) via `CalibratedClassifierCV(FrozenEstimator(winner))`.
- **Imbalance handling:** No class weights (`class_weight=None`, `scale_pos_weight=1`) and no resampling.
- **Threshold lock:** Risk-tier thresholds (`High` / `Medium` / `Low`) are fixed strictly from Validation probabilities and **never** adjusted from Test results.

## 6. Real Leakage Audit Note (`churn-v1` → `churn-v2`)
> [!IMPORTANT]
> **Disclosure:** A subtle **mutable `renewal_date` overwrite leak** in `data_generator/generator.py` was **found *after* viewing `churn-v1` test results** (the `2025-09-30` test Brier score spiked to `0.1971`, and `num__days_to_renewal` dominated SHAP at `+3.62` log-odds). Non-churners' `renewal_date` had been overwritten forward each billing cycle (`avg = 364.6d` on `2025-02-28`), while churners froze near their churn date (`avg = 145.8d`).
>
> **Fix applied:** Rebuilt `raw.subscriptions` as an **immutable renewal-period ledger** (new row per renewal cycle, `24,357` rows for `5,000` accounts), deleted stale `churn-v1` scores from `serving.account_scores`, added permanent regression test `tests/leakage/test_no_renewal_date_leakage.py`, and retrained/scored as **`churn-v2`**. On `2025-02-28`, `days_to_renewal` now averages `128.8d` (`label=0`) vs `126.5d` (`label=1`), max `365d`. Note that because `churn-v1` test metrics triggered this data fix, treat **`churn-v2`** honestly as post-audit verification of the fixed synthetic dataset.

## 7. Reported Metrics (`churn-v2`, Full 5,000-Account PostgreSQL 18.4 Run)
Run:
```powershell
.\.venv\Scripts\python.exe -m churn.train --model compare --version churn-v2 --log-mlflow --evaluate-test
```
MLflow run ID: `948911242d174c949fbcf58f8959e333` (`selected_model: xgboost_challenger`, PR-AUC delta `+0.0110`, Brier delta `-0.0007` on uncalibrated Validation `Feb 2025`).

Generated outputs:
- `artifacts/test_report.md` (aggregate + **per-test-month** `Precision@100`, `PR-AUC`, `Brier score`, and `base churn rate`)
- `artifacts/calibration_curve.png`
- `artifacts/pr_curve.png`
- MLflow tracking run in `sqlite:///mlflow.db`

## 8. Intended Use & Limitations
- **Intended users:** Customer Success Managers (ranked account list), leadership (revenue at risk), and analysts (model/experiment review).
- **SHAP caveat:** Top drivers explain the **pre-calibration model score** and must never be presented as causal proof of churn.
- **Top-100 calibration limitation (`churn-v2`, Jun–Sep 2025 test):** Overall monthly calibration is tight (`−1.85%` to `+0.91%`), **but sigmoid calibration over-predicts the Top-100 right tail by `+7.6` to `+11.9` percentage points** (`2025-06`: `0.2786` vs `0.1600`; `2025-07`: `0.2302` vs `0.1400`; `2025-08`: `0.2309` vs `0.1500`; `2025-09`: `0.2857` vs `0.2100`), while mid-high bins `7–9` slightly under-predict. Treat Top-100 EV estimates as **likely optimistic estimates**, not guaranteed savings.
- **Synthetic renewal-timing limitation (`raw.subscriptions`):** Across the `1,950` cancelled accounts, `88.5%` (`1,726`) cancel on or before `renewal_date` (`30.1%` within `[-45, 0]` days), while **`11.5%` (`224`) cancel `1–29` days *after* `renewal_date`**. This occurs because period rollover runs at `renewal_date < m_start`, so a same-month cancellation after the renewal day lands up to `+29` days past `renewal_date`. Left unchanged after audit so `churn-v2` test metrics remain reproducible.
- **Expected-value caveat:** Phase 1 `save_rate` (`0.25`) is an explicit **assumption** until Phase 2 A/B testing & EconML `TLearner` uplift modeling validate intervention effectiveness.
- **Out of scope for v1:** Real-time streaming, automatic retraining, deep learning, Kubernetes, and production drift monitoring.
