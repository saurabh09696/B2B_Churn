# Churn Model Comparison Report

> **Honesty Statement:** Data is **synthetic**. Results validate the pipeline,
> calibration, and ranking methodology — *not* real-world predictive accuracy.

- **Selected model:** `xgboost_challenger`
- **Selection basis:** **Uncalibrated Validation (Feb 2025) ONLY** (only winner calibrated on Mar 2025)
- **Class weights / resampling:** `False` / `False`
- **Numeric rule (Validation only):** `xgb_pr_auc - lr_pr_auc >= +0.0100` AND `xgb_brier - lr_brier <= +0.0000`
- **Selection rationale:** XGBoost passed both uncalibrated Validation rules: PR-AUC delta +0.0110 (>= +0.0100) AND Brier delta -0.0007 (<= +0.0000). Only winner calibrated on Mar 2025.
- **Random seed:** `42`

## Validation Comparison (Uncalibrated — Feb 2025)

| Metric | Logistic Regression | XGBoost Challenger |
| :--- | ---: | ---: |
| Rows | 3371 | 3371 |
| Base churn rate | 0.0742 | 0.0742 |
| PR-AUC | 0.1464 | 0.1575 |
| Precision@100 | 0.2200 | 0.2200 |
| Recall@100 | 0.0880 | 0.0880 |
| Brier score (lower = better) | 0.0669 | 0.0662 |

### Winner After Calibration (Mar 2025 `FrozenEstimator` → scored on Feb 2025)
- PR-AUC: `0.1575` · Precision@100: `0.2200` · Brier: `0.0668`

## Untouched Test Set Results (Jun–Sep 2025, evaluated once)

| Metric | Selected Model |
| :--- | ---: |
| Rows | 13754 |
| Positives | 1062 |
| Base churn rate | 0.0772 |
| PR-AUC | 0.1326 |
| Precision@100 | 0.1400 |
| Recall@100 | 0.0132 |
| Brier score | 0.0701 |

### Per-Month Test Breakdown (Jun–Sep 2025)

| Snapshot Month | Rows | Positives | Base Rate | PR-AUC | Precision@100 | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-06-30 | 3597 | 304 | 0.0845 | 0.1427 | 0.1600 | 0.0761 |
| 2025-07-31 | 3488 | 275 | 0.0788 | 0.1259 | 0.1400 | 0.0724 |
| 2025-08-31 | 3382 | 250 | 0.0739 | 0.1303 | 0.1500 | 0.0674 |
| 2025-09-30 | 3287 | 233 | 0.0709 | 0.1478 | 0.2100 | 0.0638 |

## Interpretation Caveats

- SHAP/linear driver explanations explain the **pre-calibration model score** and do **not** prove causation.
- `save_rate` in Phase 1 EV ranking is an explicit **assumption** until Phase 2 A/B testing and uplift modeling run.
- **Validation vs. Calibration split note:** Validation (`2025-02-28`) and Calibration (`2025-03-31`) use **strictly separate snapshot months**. However, their 90-day forward *label* windows overlap by **59 days (`2025-04-01` to `2025-05-29`)** per spec v1.0 (p. 6). Neither touches `train` (labels end `2025-02-28`) or `test` (labels start `2025-07-01`).
