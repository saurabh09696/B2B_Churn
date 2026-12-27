# B2B Churn & Retention Analytics

Reproducible, batch-scored B2B SaaS churn prediction, expected-value account ranking, and retention uplift analytics.

> **Honesty Statement:** All data in this repository is **synthetic** (`seed = 42`, `5,000` accounts, Jan 2024 – Dec 2025). Results demonstrate that the pipeline, point-in-time SQL features, calibration, explainability, expected-value ranking, API, and dashboard parity work end to end — *not* real-world predictive accuracy at any specific company.

## Milestone Status

- [x] **M0 Setup** — Repository layout, config, pinned deps, scripts, [ADR 0001](docs/decisions/0001-tech-stack-and-schemas.md)
- [x] **M1 Data** — PostgreSQL DDL (`sql/*.sql`), seeded immutable-ledger generator, COPY loader (`5,000` accounts, `4,899,047` `usage_weekly` rows, `7.77%` churn rate)
- [x] **M2 Features** — dbt staging views, `marts.fct_account_monthly_features` (`60,279` rows, `65/65` PASS), singular tests, mutation-based leakage suite
- [x] **M3 Baseline** — Canonical feature contract, time-split overlap guards, metrics, EV decision layer, LogReg + `FrozenEstimator` calibration, EDA notebook
- [x] **M4 Model** — Uncalibrated Validation dual rule (`PR-AUC` + `Brier`), winner-only calibration, XGBoost 3.5.0 + SHAP 0.54.1, MLflow SQLite tracking, `churn-v2` live PG 18 run (`test_report.md` + plots + `model_card.md`)
- [x] **M5 Delivery** — Expected-value ranking, FastAPI (`api/{schemas,repository,main}.py`), **current interactive 4-page HTML dashboard** (`dashboard/build_dashboard.py` → `dashboard/dashboard.html`), live API == HTML dashboard parity (`38/38` pytest PASS, 0 skipped). **Power BI Desktop `.pbix`: planned** *(spec ready in [POWER_BI_SPEC.md](dashboard/POWER_BI_SPEC.md); to be built after the project is complete)*
- [x] **M6 Engineering** — GitHub Actions CI ([ci.yml](.github/workflows/ci.yml)), [architecture.md](docs/architecture.md), [data_dictionary.md](docs/data_dictionary.md), final README
- [x] **M7 Experiment (Phase 2)** — Power analysis on actual eligible churn rate (`13.52%`, underpowered for 33% drop), unbiased simulated A/B test (`flip_p = min(1, abs(d)/actual_p0)`), EconML `TLearner`, held-out Qini `+1.5001` (95% bootstrap CI `[-2.1763, +5.2675]`; constant avg RMSE `0.03211` beats `TLearner` `0.06036`)

## Verified Full-Scale Results (`churn-v2`, PostgreSQL 18.4, Seed `42`)

- **Model selection rule (uncalibrated Validation `Feb 2025` only, no class weights/resampling):** choose XGBoost only if `PR-AUC delta >= +0.0100` AND `Brier delta <= 0.0000`.
- **Outcome:** `xgboost_challenger` won (`PR-AUC +0.0110`, `Brier -0.0007`), then **only** XGBoost was calibrated on `Mar 2025` via `CalibratedClassifierCV(FrozenEstimator(...))`.
- **Untouched Test Set (`Jun–Sep 2025`, `n = 13,754`, base rate `0.0772`):** aggregate `PR-AUC = 0.1326`, `Precision@100 = 0.1400`, `Brier = 0.0701` (steady across all 4 months: `0.0761`, `0.0724`, `0.0674`, `0.0638`).
- **Tests:** `dbt build` **`PASS=65/65`** · `ruff check .` **`0 errors`** · `pytest -v` **`38 passed, 0 skipped`**.
- **Top-100 Calibration & Leakage Audit:** See [docs/model_card.md](docs/model_card.md) for the honest disclosure of the `churn-v1` `renewal_date` overwrite leak fix, the `+7.6` to `+11.9` pp Top-100 right-tail over-prediction warning, and the `11.5%` post-renewal cancellation timing note.

## Rebuild Everything From Scratch (Windows PowerShell)

```powershell
# 1. Setup venv and install pinned packages (Python 3.12)
.\scripts\setup.ps1

# 2. Copy .env.example -> .env and set DB_PASSWORD (never commit .env!)
#    Use local PostgreSQL 18 OR Docker PostgreSQL 16 (`docker compose up -d`).

# 3. Generate & load full dataset, build dbt marts, train, score, build dashboard, test
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m data_generator.run --scale full --seed 42 --init-db --replace
.\.venv\Scripts\dbt.exe build --project-dir dbt --profiles-dir dbt
.\.venv\Scripts\python.exe -m churn.train --model compare --version churn-v2 --log-mlflow --evaluate-test
.\.venv\Scripts\python.exe -m churn.score --version churn-v2
.\.venv\Scripts\python.exe dashboard\build_dashboard.py
.\.venv\Scripts\pytest.exe -v

# 4. Run FastAPI locally (docs at http://127.0.0.1:8000/docs)
.\scripts\run_api.ps1
```

## Model Results Charts (`churn-v2`, Synthetic Data)

- [docs/test_report.md](docs/test_report.md) — Validation comparison, untouched Test aggregate, and per-month breakdown
- [docs/phase2_report.md](docs/phase2_report.md) — Phase 2 simulated A/B test, unbiased Monte Carlo check, Qini bootstrap CI, and honest limits
- [docs/calibration_curve.png](docs/calibration_curve.png) — Calibration reliability curve (Test, `Jun–Sep 2025`)
- [docs/pr_curve.png](docs/pr_curve.png) — Precision-Recall curve vs. base churn rate
- [docs/qini_curve.png](docs/qini_curve.png) — Held-out Qini curve (**simulated outcomes**)
- [docs/screenshots/](docs/screenshots/) — Folder for dashboard screenshots *(add PNGs here when captured)*

![Calibration Curve](docs/calibration_curve.png)
![Precision-Recall Curve](docs/pr_curve.png)
![Qini Curve (Simulated Outcomes)](docs/qini_curve.png)

## Documentation Map

- [docs/architecture.md](docs/architecture.md) — Mermaid diagram, 5-schema layout, separation & leakage safeguards
- [docs/data_dictionary.md](docs/data_dictionary.md) — Column-level reference for `raw`, `marts`, `serving`, `sim_hidden`
- [docs/model_card.md](docs/model_card.md) — Purpose, splits (incl. 59-day val/cal overlap note), leak audit, limits
- [docs/test_report.md](docs/test_report.md) — Saved model comparison & per-month test metrics (`churn-v2`)
- [docs/phase2_report.md](docs/phase2_report.md) — Phase 2 simulated experiment & uplift evaluation report
- [dashboard/POWER_BI_SPEC.md](dashboard/POWER_BI_SPEC.md) — **Planned** Power BI Desktop `.pbix` setup, DAX measures, ROI Simulator & warning banner
- [docs/decisions/0001-tech-stack-and-schemas.md](docs/decisions/0001-tech-stack-and-schemas.md) — ADR 0001

## Out of Scope for v1

Real-time streaming, automatic retraining, Kubernetes, deep learning, and production drift/monitoring pipelines.
