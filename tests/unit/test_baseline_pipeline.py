"""End-to-end pure-Python smoke test for M3 LogReg + FrozenEstimator calibration + scoring."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.score import score_snapshot_dataframe
from churn.train import fit_and_calibrate_logreg, save_model_bundle


def _make_synthetic_feature_frame(seed: int = 42) -> pd.DataFrame:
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
        for i in range(180):
            seat_util = float(rng.uniform(0.1, 1.0))
            usage_ratio = float(rng.uniform(0.3, 1.4))
            late_inv = int(rng.poisson(0.7))
            open_tkt = int(rng.poisson(0.8))
            days_ren = int(rng.integers(0, 180))
            logit = -2.8 + 1.8 * (1 - seat_util) + 1.2 * max(0, 1 - usage_ratio) + 0.6 * late_inv
            prob = 1.0 / (1.0 + np.exp(-logit))
            churned = int(rng.random() < prob)
            rows.append(
                {
                    "account_id": f"ACC-{i:04d}",
                    "snapshot_date": s,
                    "industry": (
                        None if rng.random() < 0.05 else str(rng.choice(["fintech", "smb"]))
                    ),
                    "company_size": str(rng.choice(["startup", "smb", "mid_market", "enterprise"])),
                    "account_age_days": int(rng.integers(40, 700)),
                    "is_usage_history_complete": bool(rng.random() > 0.12),
                    "arr": float(rng.uniform(120_000, 3_000_000)),
                    "days_to_renewal": days_ren,
                    "seat_utilization": seat_util,
                    "usage_ratio": None if rng.random() < 0.05 else usage_ratio,
                    "late_invoices_90d": late_inv,
                    "tickets_90d": open_tkt + int(rng.poisson(0.6)),
                    "open_tickets": open_tkt,
                    "churned_next_90d": churned,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_baseline_train_calibrate_score_smoke(tmp_path: Path) -> None:
    df = _make_synthetic_feature_frame(seed=42)
    bundle = fit_and_calibrate_logreg(df, evaluate_test=False)

    assert "test_calibrated" not in bundle["report"]
    val_metrics = bundle["report"]["validation_calibrated"]
    assert 0.0 < val_metrics["pr_auc"] <= 1.0
    assert 0.0 <= val_metrics["brier_score"] <= 1.0

    # Score the latest snapshot using the trained bundle.
    latest_snap = df[df["snapshot_date"] == date(2025, 7, 31)].copy()
    bundle["model_version"] = "logreg-smoke"
    scored = score_snapshot_dataframe(bundle, latest_snap)

    assert len(scored) == len(latest_snap)
    assert scored["churn_probability"].between(0.0, 1.0).all()
    assert set(scored["risk_tier"]).issubset({"High", "Medium", "Low"})
    assert scored["expected_value"].is_monotonic_decreasing
    assert len(scored["top_drivers"].iloc[0]) == 3

    saved = save_model_bundle(bundle, version="logreg-smoke", out_dir=tmp_path)
    assert saved.exists()
    assert (tmp_path / "logreg-smoke_report.json").exists()
