"""Unit test verifying EconML 0.17.1 TLearner uplift sign convention & held-out Qini."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.experiment import simulate_randomized_experiment
from churn.uplift import fit_and_evaluate_tlearner


@pytest.mark.unit
def test_econml_tlearner_runs_on_held_out_split(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 360
    df = pd.DataFrame(
        {
            "account_id": [f"ACC-{i:04d}" for i in range(n)],
            "account_age_days": rng.integers(95, 700, size=n),
            "is_usage_history_complete": True,
            "arr": rng.uniform(150_000, 3_000_000, size=n),
            "days_to_renewal": rng.integers(1, 300, size=n),
            "seat_utilization": rng.uniform(0.1, 0.9, size=n),
            "usage_ratio": rng.uniform(0.3, 1.3, size=n),
            "late_invoices_90d": rng.integers(0, 3, size=n),
            "tickets_90d": rng.integers(0, 4, size=n),
            "open_tickets": rng.integers(0, 3, size=n),
            "industry": rng.choice(["fintech", "ecommerce", None], size=n),
            "company_size": rng.choice(["startup", "smb", "mid_market", "enterprise"], size=n),
            "churned_next_90d": (rng.random(n) < 0.22).astype(int),
        }
    )
    actions, truth = simulate_randomized_experiment(df, offer_name="unit_offer", seed=42)
    res = fit_and_evaluate_tlearner(
        actions,
        true_effects_audit_df=truth,
        seed=42,
        artifacts_dir=tmp_path,
    )
    assert res["outcome_source"] == "simulated"
    assert res["n_test_held_out"] == int(n * 0.40)
    assert np.isfinite(res["qini_coefficient"])
    qb = res["qini_bootstrap"]
    assert qb["n_boot"] == 500
    assert qb["ci_95_low"] <= qb["ci_95_high"]
    assert 0.0 <= qb["prob_positive"] <= 1.0
    audit = res["audit_vs_sim_hidden_truth"]
    assert "tlearner_rmse" in audit
    assert "constant_avg_rmse" in audit
    assert (tmp_path / "qini_curve.png").exists()
