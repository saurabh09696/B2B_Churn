"""Unit tests for M4 XGBoost challenger, SHAP 0.54.1 compatibility, MLflow & reporting."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.score import score_snapshot_dataframe
from churn.train import _select_best_model, fit_and_compare_models


def _make_feature_frame(seed: int = 42, rows_per_month: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    snap_dates = [
        date(2024, 6, 30),
        date(2024, 9, 30),
        date(2024, 11, 30),
        date(2025, 2, 28),
        date(2025, 3, 31),
        date(2025, 7, 31),
    ]
    rows: list[dict] = []
    for s in snap_dates:
        for i in range(rows_per_month):
            seat_util = float(rng.uniform(0.1, 1.0))
            usage_ratio = float(rng.uniform(0.25, 1.4))
            late_inv = int(rng.poisson(0.7))
            open_tkt = int(rng.poisson(0.9))
            days_ren = int(rng.integers(0, 180))
            # Mild non-linearity so XGBoost + SHAP have genuine signal to learn.
            risk_spike = 1.1 if (seat_util < 0.35 and late_inv >= 1) else 0.0
            logit = (
                -2.8
                + 1.6 * (1 - seat_util)
                + 1.1 * max(0, 1 - usage_ratio)
                + 0.5 * late_inv
                + risk_spike
            )
            prob = 1.0 / (1.0 + np.exp(-logit))
            rows.append(
                {
                    "account_id": f"ACC-{i:04d}",
                    "snapshot_date": s,
                    "industry": (
                        None if rng.random() < 0.05 else str(rng.choice(["fintech", "edtech"]))
                    ),
                    "company_size": str(rng.choice(["startup", "smb", "mid_market", "enterprise"])),
                    "account_age_days": int(rng.integers(40, 700)),
                    "is_usage_history_complete": bool(rng.random() > 0.12),
                    "arr": float(rng.uniform(120_000, 3_000_000)),
                    "days_to_renewal": days_ren,
                    "seat_utilization": seat_util,
                    "usage_ratio": None if rng.random() < 0.05 else usage_ratio,
                    "late_invoices_90d": late_inv,
                    "tickets_90d": open_tkt + int(rng.poisson(0.5)),
                    "open_tickets": open_tkt,
                    "churned_next_90d": int(rng.random() < prob),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_selection_rule_checks_pr_auc_and_brier() -> None:
    # Fails PR-AUC threshold -> keeps LogReg.
    selected, reason = _select_best_model(
        {"pr_auc": 0.450, "brier_score": 0.060},
        {"pr_auc": 0.455, "brier_score": 0.058},
        min_pr_auc_gain=0.01,
        max_brier_degradation=0.0,
    )
    assert selected == "logreg_baseline"
    assert "Kept simpler" in reason

    # Passes PR-AUC (+0.03) BUT degrades Brier (+0.005 > 0.0) -> still keeps LogReg!
    selected_brier_fail, _ = _select_best_model(
        {"pr_auc": 0.450, "brier_score": 0.060},
        {"pr_auc": 0.480, "brier_score": 0.065},
        min_pr_auc_gain=0.01,
        max_brier_degradation=0.0,
    )
    assert selected_brier_fail == "logreg_baseline"

    # Passes BOTH PR-AUC and Brier -> selects XGBoost!
    selected_win, _ = _select_best_model(
        {"pr_auc": 0.450, "brier_score": 0.060},
        {"pr_auc": 0.480, "brier_score": 0.058},
        min_pr_auc_gain=0.01,
        max_brier_degradation=0.0,
    )
    assert selected_win == "xgboost_challenger"


@pytest.mark.unit
def test_xgboost_shap_calibration_mlflow_and_report(tmp_path: Path) -> None:
    df = _make_feature_frame(seed=42)
    tracking_db = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{tracking_db.as_posix()}"

    bundle = fit_and_compare_models(
        df,
        param_grid=({"n_estimators": 40, "max_depth": 3, "learning_rate": 0.08, "subsample": 0.8},),
        evaluate_test=True,
        artifacts_dir=tmp_path,
        mlflow_tracking_uri=tracking_uri,
        version="challenger-smoke",
    )

    assert bundle["model_family"] in {"logreg_baseline", "xgboost_challenger"}
    assert bundle["report"]["selection_basis"] == "validation_uncalibrated"
    assert bundle["report"]["uses_class_weights"] is False
    assert bundle["report"]["uses_resampling"] is False
    assert "winner_validation_calibrated" in bundle["report"]
    # Confirm non-winner was NOT calibrated in candidate metrics.
    for cand in bundle["report"]["candidates"].values():
        assert "validation_calibrated" not in cand
    assert "mlflow_run_id" in bundle
    assert tracking_db.exists()
    assert (tmp_path / "calibration_curve.png").exists()
    assert (tmp_path / "pr_curve.png").exists()
    assert (tmp_path / "test_report.md").exists()
    assert "test_calibrated" in bundle["report"]
    assert "test_monthly_metrics" in bundle["report"]
    monthly = bundle["report"]["test_monthly_metrics"]
    assert len(monthly) >= 1
    assert "precision_at_100" in monthly[0]
    assert "brier_score" in monthly[0]
    report_text = (tmp_path / "test_report.md").read_text(encoding="utf-8")
    assert "Per-Month Test Breakdown" in report_text
    assert "59 days" in report_text

    # Force scoring via selected bundle first.
    latest_snap = df[df["snapshot_date"] == date(2025, 7, 31)].head(20).copy()
    scored = score_snapshot_dataframe(bundle, latest_snap)
    assert len(scored) == 20
    assert scored["churn_probability"].between(0.0, 1.0).all()
    assert len(scored["top_drivers"].iloc[0]) == 3
    assert scored["top_drivers"].iloc[0][0]["note"] == "model_score_driver_not_causal"


@pytest.mark.unit
def test_shap_tree_explainer_with_xgboost_3x() -> None:
    from churn.explain import explain_predictions
    from churn.features import TARGET_COLUMN, validate_feature_frame
    from churn.train import build_xgboost_pipeline

    df = _make_feature_frame(seed=7, rows_per_month=80)
    X = validate_feature_frame(df, require_target=True)
    y = df[TARGET_COLUMN].astype(int).to_numpy()
    xgb_pipe = build_xgboost_pipeline(random_seed=7, n_estimators=25, max_depth=3)
    xgb_pipe.fit(X, y)

    drivers = explain_predictions(xgb_pipe, X.head(5), model_family="xgboost_challenger", top_n=3)
    assert len(drivers) == 5
    assert len(drivers[0]) == 3
    assert drivers[0][0]["direction"] in {"increases_risk", "reduces_risk"}
    assert drivers[0][0]["note"] == "model_score_driver_not_causal"


@pytest.mark.unit
def test_no_class_weights_and_thresholds_independent_of_test(tmp_path: Path) -> None:
    from churn.train import build_logreg_pipeline, build_xgboost_pipeline

    lr_clf = build_logreg_pipeline().named_steps["classifier"]
    xgb_clf = build_xgboost_pipeline().named_steps["classifier"]
    assert lr_clf.class_weight is None
    assert xgb_clf.scale_pos_weight in (None, 1)

    df = _make_feature_frame(seed=42, rows_per_month=100)
    grid = ({"n_estimators": 30, "max_depth": 3, "learning_rate": 0.08, "subsample": 0.8},)
    b_no_test = fit_and_compare_models(
        df, param_grid=grid, evaluate_test=False, artifacts_dir=tmp_path / "a"
    )
    b_with_test = fit_and_compare_models(
        df, param_grid=grid, evaluate_test=True, artifacts_dir=tmp_path / "b"
    )
    assert b_no_test["model_family"] == b_with_test["model_family"]
    assert b_no_test["risk_tier_thresholds"] == b_with_test["risk_tier_thresholds"]
