"""Training pipeline: Logistic Regression baseline vs XGBoost challenger.

Includes:
- Shared scikit-learn preprocessing (fitted on Train only)
- Probability calibration via CalibratedClassifierCV(FrozenEstimator(...))
- Transparent model selection rule (keep simpler LogReg unless XGBoost clearly beats it)
- MLflow experiment tracking (SQLite backend)
- Plots (calibration curve, PR curve) & Markdown comparison report

Reads strictly from `marts.fct_account_monthly_features`.

Examples:
    python -m churn.train --model logreg --version logreg-v1
    python -m churn.train --model compare --version churn-v1 --log-mlflow --evaluate-test
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn.db import create_db_engine
from churn.decide import RiskTierThresholds, fit_tier_thresholds
from churn.explain import explain_predictions
from churn.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    validate_feature_frame,
)
from churn.metrics import compute_binary_metrics, compute_monthly_metrics
from churn.reporting import (
    save_calibration_plot,
    save_pr_curve_plot,
    write_comparison_report_md,
)
from churn.settings import PROJECT_ROOT, AppConfig, get_env_settings, load_app_config
from churn.splits import describe_split_boundaries, split_by_time, summarize_splits

logger = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

XGB_PARAM_GRID: tuple[dict[str, Any], ...] = (
    {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8},
    {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8},
    {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8},
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.03, "subsample": 0.85},
)


def build_preprocessor() -> ColumnTransformer:
    """Build shared numeric + categorical ColumnTransformer (fitted on Train only)."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CATEGORICAL_FEATURES)),
        ]
    )


def build_logreg_pipeline(random_seed: int = 42) -> Pipeline:
    """Build Logistic Regression baseline pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def build_xgboost_pipeline(
    random_seed: int = 42,
    *,
    n_estimators: int = 150,
    max_depth: int = 3,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.85,
) -> Pipeline:
    """Build XGBoost challenger pipeline (no resampling by default, per spec)."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    eval_metric="logloss",
                    random_state=random_seed,
                    n_jobs=2,
                ),
            ),
        ]
    )


def _calibrate_pipeline(
    base_pipeline: Pipeline,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    method: str = "sigmoid",
) -> CalibratedClassifierCV:
    """Calibrate a fitted pipeline using FrozenEstimator (cv='prefit' is deprecated)."""
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_pipeline),
        method=method,
    )
    calibrator.fit(X_cal, y_cal)
    return calibrator


def fit_and_calibrate_logreg(
    df: pd.DataFrame,
    *,
    app_config: AppConfig | None = None,
    calibration_method: str = "sigmoid",
    evaluate_test: bool = False,
) -> dict[str, Any]:
    """Fit baseline LogReg on Train, calibrate on Calibration, evaluate on Validation."""
    cfg = app_config or load_app_config()
    splits = split_by_time(df, cfg)
    split_summary = summarize_splits(splits)

    if splits.train.empty or splits.validation.empty or splits.calibration.empty:
        raise ValueError(f"One or more required splits are empty: {split_summary}")

    X_train = validate_feature_frame(splits.train, require_target=True)
    y_train = splits.train[TARGET_COLUMN].astype(int).to_numpy()
    X_val = validate_feature_frame(splits.validation, require_target=True)
    y_val = splits.validation[TARGET_COLUMN].astype(int).to_numpy()
    X_cal = validate_feature_frame(splits.calibration, require_target=True)
    y_cal = splits.calibration[TARGET_COLUMN].astype(int).to_numpy()

    base_pipeline = build_logreg_pipeline(random_seed=cfg.random_seed)
    base_pipeline.fit(X_train, y_train)
    calibrator = _calibrate_pipeline(base_pipeline, X_cal, y_cal, method=calibration_method)

    val_raw_probs = base_pipeline.predict_proba(X_val)[:, 1]
    val_cal_probs = calibrator.predict_proba(X_val)[:, 1]
    thresholds: RiskTierThresholds = fit_tier_thresholds(val_cal_probs)

    report: dict[str, Any] = {
        "model_family": "logreg_baseline",
        "calibration_method": calibration_method,
        "random_seed": cfg.random_seed,
        "feature_columns": list(FEATURE_COLUMNS),
        "splits": split_summary,
        "risk_tier_thresholds": asdict(thresholds),
        "validation_uncalibrated": compute_binary_metrics(y_val, val_raw_probs),
        "validation_calibrated": compute_binary_metrics(y_val, val_cal_probs),
    }

    if evaluate_test and not splits.test.empty:
        X_test = validate_feature_frame(splits.test, require_target=True)
        y_test = splits.test[TARGET_COLUMN].astype(int).to_numpy()
        test_probs = calibrator.predict_proba(X_test)[:, 1]
        report["test_calibrated"] = compute_binary_metrics(y_test, test_probs)

    return {
        "model_family": "logreg_baseline",
        "feature_columns": list(FEATURE_COLUMNS),
        "base_pipeline": base_pipeline,
        "calibrated_model": calibrator,
        "risk_tier_thresholds": asdict(thresholds),
        "report": report,
    }


def extract_linear_top_drivers(
    base_pipeline: Pipeline,
    X: pd.DataFrame,
    top_n: int = 3,
) -> list[list[dict[str, Any]]]:
    """Backwards-compatible helper delegating to churn.explain.explain_predictions."""
    return explain_predictions(base_pipeline, X, model_family="logreg_baseline", top_n=top_n)


def _select_best_model(
    lr_val_metrics: dict[str, Any],
    xgb_val_metrics: dict[str, Any],
    min_pr_auc_gain: float,
    max_brier_degradation: float = 0.0,
) -> tuple[str, str]:
    """Numeric rule evaluated on UNCALIBRATED Validation (Feb 2025) ONLY.

    Select XGBoost over Logistic Regression ONLY if BOTH hold:
      1) xgb_pr_auc - lr_pr_auc >= min_pr_auc_gain
      2) xgb_brier  - lr_brier  <= max_brier_degradation
    Otherwise keep the simpler Logistic Regression baseline.
    Only the winning model is calibrated afterwards on Calibration (Mar 2025).
    """
    lr_pr = float(lr_val_metrics["pr_auc"])
    xgb_pr = float(xgb_val_metrics["pr_auc"])
    lr_brier = float(lr_val_metrics["brier_score"])
    xgb_brier = float(xgb_val_metrics["brier_score"])
    pr_delta = xgb_pr - lr_pr
    brier_delta = xgb_brier - lr_brier

    if pr_delta >= min_pr_auc_gain and brier_delta <= max_brier_degradation:
        return (
            "xgboost_challenger",
            f"XGBoost passed both uncalibrated Validation rules: PR-AUC delta {pr_delta:+.4f} "
            f"(>= +{min_pr_auc_gain:.4f}) AND Brier delta {brier_delta:+.4f} "
            f"(<= {max_brier_degradation:+.4f}). Only winner calibrated on Mar 2025.",
        )
    return (
        "logreg_baseline",
        f"Kept simpler Logistic Regression: XGBoost uncalibrated Validation PR-AUC delta was "
        f"{pr_delta:+.4f} (need >= +{min_pr_auc_gain:.4f}) and Brier delta was "
        f"{brier_delta:+.4f} (need <= {max_brier_degradation:+.4f}). "
        "Only winner calibrated on Mar 2025.",
    )


def _log_mlflow_run(
    tracking_uri: str,
    *,
    version: str,
    comparison: dict[str, Any],
    selected_model_path: Path | None,
    artifact_paths: list[Path],
) -> str:
    """Log parameters, metrics, seed, and artifacts to MLflow SQLite backend."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("b2b_churn_v1")

    with mlflow.start_run(run_name=version) as run:
        mlflow.log_params(
            {
                "version": version,
                "random_seed": comparison["random_seed"],
                "selected_model": comparison["selected_model"],
                "calibration_method": comparison["calibration_method"],
                "min_pr_auc_gain": comparison["min_pr_auc_gain"],
                "max_brier_degradation": comparison["max_brier_degradation"],
                **{
                    f"xgb_{k}": v
                    for k, v in comparison["candidates"]["xgboost_challenger"][
                        "best_params"
                    ].items()
                },
            }
        )
        for family in ("logreg_baseline", "xgboost_challenger"):
            vm = comparison["candidates"][family]["validation_uncalibrated"]
            prefix = "lr_val_uncal" if family == "logreg_baseline" else "xgb_val_uncal"
            mlflow.log_metrics(
                {
                    f"{prefix}_pr_auc": vm["pr_auc"],
                    f"{prefix}_precision_at_100": vm["precision_at_100"],
                    f"{prefix}_recall_at_100": vm["recall_at_100"],
                    f"{prefix}_brier": vm["brier_score"],
                }
            )
        win_cal = comparison["winner_validation_calibrated"]
        mlflow.log_metrics(
            {
                "winner_val_cal_pr_auc": win_cal["pr_auc"],
                "winner_val_cal_brier": win_cal["brier_score"],
            }
        )
        if "test_calibrated" in comparison:
            tm = comparison["test_calibrated"]
            mlflow.log_metrics(
                {
                    "test_pr_auc": tm["pr_auc"],
                    "test_precision_at_100": tm["precision_at_100"],
                    "test_recall_at_100": tm["recall_at_100"],
                    "test_brier": tm["brier_score"],
                    "test_base_churn_rate": tm["base_churn_rate"],
                }
            )
        for path in artifact_paths:
            if path.exists():
                mlflow.log_artifact(str(path))
        if selected_model_path is not None and selected_model_path.exists():
            mlflow.log_artifact(str(selected_model_path), artifact_path="model")
        return str(run.info.run_id)


def fit_and_compare_models(
    df: pd.DataFrame,
    *,
    app_config: AppConfig | None = None,
    calibration_method: str = "sigmoid",
    min_pr_auc_gain: float | None = None,
    max_brier_degradation: float | None = None,
    param_grid: tuple[dict[str, Any], ...] = XGB_PARAM_GRID,
    evaluate_test: bool = False,
    artifacts_dir: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    version: str = "churn-v1",
) -> dict[str, Any]:
    """Train LogReg baseline + XGBoost challenger, calibrate both, select winner, save plots."""
    cfg = app_config or load_app_config()
    pr_gain_req = (
        cfg.modeling.min_pr_auc_gain if min_pr_auc_gain is None else min_pr_auc_gain
    )
    brier_tol = (
        cfg.modeling.max_brier_degradation
        if max_brier_degradation is None
        else max_brier_degradation
    )
    top_k = cfg.modeling.top_k
    splits = split_by_time(df, cfg)
    split_summary = summarize_splits(splits)
    split_boundaries = describe_split_boundaries(cfg.splits, horizon_days=cfg.features.horizon_days)

    if splits.train.empty or splits.validation.empty or splits.calibration.empty:
        raise ValueError(f"One or more required splits are empty: {split_summary}")

    X_train = validate_feature_frame(splits.train, require_target=True)
    y_train = splits.train[TARGET_COLUMN].astype(int).to_numpy()
    X_val = validate_feature_frame(splits.validation, require_target=True)
    y_val = splits.validation[TARGET_COLUMN].astype(int).to_numpy()
    X_cal = validate_feature_frame(splits.calibration, require_target=True)
    y_cal = splits.calibration[TARGET_COLUMN].astype(int).to_numpy()

    # 1. Baseline Logistic Regression (no class weights, no resampling).
    lr_base = build_logreg_pipeline(random_seed=cfg.random_seed)
    lr_base.fit(X_train, y_train)
    lr_val_raw = lr_base.predict_proba(X_val)[:, 1]

    # 2. Challenger XGBoost — small reproducible grid search on Validation (no class weights).
    best_score = -1.0
    best_params: dict[str, Any] = dict(param_grid[0])
    best_xgb_base: Pipeline | None = None
    for params in param_grid:
        candidate = build_xgboost_pipeline(random_seed=cfg.random_seed, **params)
        candidate.fit(X_train, y_train)
        val_p = candidate.predict_proba(X_val)[:, 1]
        score = float(average_precision_score(y_val, val_p)) if len(np.unique(y_val)) > 1 else 0.0
        if score > best_score:
            best_score = score
            best_params = dict(params)
            best_xgb_base = candidate

    assert best_xgb_base is not None
    xgb_val_raw = best_xgb_base.predict_proba(X_val)[:, 1]

    # 3. Select winner using UNCALIBRATED Validation (Feb 2025) PR-AUC and Brier ONLY.
    lr_val_uncal_metrics = compute_binary_metrics(y_val, lr_val_raw, top_k=top_k)
    xgb_val_uncal_metrics = compute_binary_metrics(y_val, xgb_val_raw, top_k=top_k)
    selected_family, reason = _select_best_model(
        lr_val_uncal_metrics,
        xgb_val_uncal_metrics,
        min_pr_auc_gain=pr_gain_req,
        max_brier_degradation=brier_tol,
    )

    sel_base = best_xgb_base if selected_family == "xgboost_challenger" else lr_base

    # 4. Calibrate ONLY the winning model on Calibration (Mar 2025).
    sel_cal = _calibrate_pipeline(sel_base, X_cal, y_cal, method=calibration_method)
    sel_val_cal_probs = sel_cal.predict_proba(X_val)[:, 1]
    winner_val_cal_metrics = compute_binary_metrics(y_val, sel_val_cal_probs, top_k=top_k)

    # 5. Lock risk tier thresholds strictly from Validation (BEFORE any Test evaluation!).
    thresholds: RiskTierThresholds = fit_tier_thresholds(sel_val_cal_probs)

    comparison: dict[str, Any] = {
        "model_version": version,
        "selected_model": selected_family,
        "selection_reason": reason,
        "selection_basis": "validation_uncalibrated",
        "uses_class_weights": False,
        "uses_resampling": False,
        "min_pr_auc_gain": pr_gain_req,
        "max_brier_degradation": brier_tol,
        "calibration_method": calibration_method,
        "random_seed": cfg.random_seed,
        "feature_columns": list(FEATURE_COLUMNS),
        "splits": split_summary,
        "split_boundaries": split_boundaries,
        "risk_tier_thresholds": asdict(thresholds),
        "candidates": {
            "logreg_baseline": {
                "validation_uncalibrated": lr_val_uncal_metrics,
            },
            "xgboost_challenger": {
                "best_params": best_params,
                "validation_uncalibrated": xgb_val_uncal_metrics,
            },
        },
        "winner_validation_calibrated": winner_val_cal_metrics,
    }

    plot_y = y_val
    plot_probs = {
        f"{selected_family} (val, calibrated)": sel_val_cal_probs,
    }
    if evaluate_test and not splits.test.empty:
        X_test = validate_feature_frame(splits.test, require_target=True)
        y_test = splits.test[TARGET_COLUMN].astype(int).to_numpy()
        test_probs = sel_cal.predict_proba(X_test)[:, 1]
        comparison["test_calibrated"] = compute_binary_metrics(y_test, test_probs, top_k=top_k)
        comparison["test_monthly_metrics"] = compute_monthly_metrics(
            splits.test["snapshot_date"].to_numpy(),
            y_test,
            test_probs,
            top_k=top_k,
        )
        plot_y = y_test
        plot_probs = {f"{selected_family} (test, calibrated)": test_probs}

    out_dir = artifacts_dir or DEFAULT_ARTIFACTS_DIR
    cal_plot = save_calibration_plot(plot_y, plot_probs, out_dir / "calibration_curve.png")
    pr_plot = save_pr_curve_plot(plot_y, plot_probs, out_dir / "pr_curve.png")
    md_report = write_comparison_report_md(comparison, out_dir / "test_report.md")

    bundle: dict[str, Any] = {
        "model_version": version,
        "model_family": selected_family,
        "feature_columns": list(FEATURE_COLUMNS),
        "base_pipeline": sel_base,
        "calibrated_model": sel_cal,
        "risk_tier_thresholds": asdict(thresholds),
        "report": comparison,
        "artifact_paths": [str(cal_plot), str(pr_plot), str(md_report)],
    }

    saved_path: Path | None = None
    if mlflow_tracking_uri:
        saved_path = save_model_bundle(bundle, version=version, out_dir=out_dir / "models")
        run_id = _log_mlflow_run(
            mlflow_tracking_uri,
            version=version,
            comparison=comparison,
            selected_model_path=saved_path,
            artifact_paths=[cal_plot, pr_plot, md_report],
        )
        bundle["mlflow_run_id"] = run_id
        comparison["mlflow_run_id"] = run_id

    return bundle


def load_features_from_db(schema: str = "marts") -> pd.DataFrame:
    """Load the point-in-time feature table from PostgreSQL."""
    engine = create_db_engine()
    query = (
        f"SELECT * FROM {schema}.fct_account_monthly_features "
        "ORDER BY snapshot_date, account_id"
    )
    return pd.read_sql(query, engine)


def save_model_bundle(bundle: dict[str, Any], version: str, out_dir: Path | None = None) -> Path:
    """Persist fitted model bundle and JSON report under artifacts/models/."""
    target_dir = out_dir or DEFAULT_MODEL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / f"{version}.joblib"
    report_path = target_dir / f"{version}_report.json"
    joblib.dump({**bundle, "model_version": version}, model_path)
    report_path.write_text(json.dumps(bundle["report"], indent=2), encoding="utf-8")
    logger.info("Saved model bundle to %s and report to %s", model_path, report_path)
    return model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & compare churn models")
    parser.add_argument("--model", choices=("logreg", "compare"), default="compare")
    parser.add_argument("--version", default="churn-v1")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate once on untouched Test split (Jun-Sep 2025)",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="Log run params, metrics, and artifacts to MLflow SQLite backend",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    cfg = load_app_config()
    logger.info("Loading features from %s.fct_account_monthly_features...", cfg.schemas.marts)
    df = load_features_from_db(schema=cfg.schemas.marts)

    if args.model == "logreg":
        bundle = fit_and_calibrate_logreg(df, app_config=cfg, evaluate_test=args.evaluate_test)
        save_model_bundle(bundle, version=args.version)
    else:
        tracking_uri = get_env_settings().mlflow_tracking_uri if args.log_mlflow else None
        bundle = fit_and_compare_models(
            df,
            app_config=cfg,
            evaluate_test=args.evaluate_test,
            mlflow_tracking_uri=tracking_uri,
            version=args.version,
        )
        if not args.log_mlflow:
            save_model_bundle(bundle, version=args.version)

    print(json.dumps(bundle["report"], indent=2))


if __name__ == "__main__":
    main()
