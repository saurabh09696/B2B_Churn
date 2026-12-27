"""Unit tests for Phase 2 power analysis, simulated A/B test, and eligibility checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.experiment import (
    analyze_ab_test,
    check_simulation_bias,
    compute_required_sample_per_group,
    run_power_analysis,
    simulate_randomized_experiment,
)


@pytest.mark.unit
def test_power_analysis_matches_spec_reference_and_uses_actual_rate() -> None:
    # Spec p. 7 reference check: 30% -> 20%, alpha=0.05, power=0.80 => ~292 per group.
    n_ref = compute_required_sample_per_group(0.30, 0.20, alpha=0.05, power=0.80)
    assert 285 <= n_ref <= 300

    # Actual churn rate = 15% (NOT 30%!) should require far more accounts than 292/group.
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "account_id": [f"ACC-{i:04d}" for i in range(400)],
            "churned_next_90d": (rng.random(400) < 0.15).astype(int),
        }
    )
    res = run_power_analysis(df, relative_drop=0.33, alpha=0.05, power=0.80)
    assert res.baseline_churn_rate == pytest.approx(df["churned_next_90d"].mean(), abs=1e-4)
    assert res.required_per_group > 400
    assert res.has_enough_accounts is False


@pytest.mark.unit
def test_simulated_ab_test_labels_outcomes_and_balances_groups() -> None:
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame(
        {
            "account_id": [f"ACC-{i:04d}" for i in range(n)],
            "late_invoices_90d": rng.integers(0, 3, size=n),
            "open_tickets": rng.integers(0, 3, size=n),
            "company_size": rng.choice(["startup", "smb", "enterprise"], size=n),
            "churned_next_90d": (rng.random(n) < 0.25).astype(int),
        }
    )
    actions, truth = simulate_randomized_experiment(df, offer_name="test_offer", seed=7)
    assert len(actions) == len(truth) == n
    assert set(actions["outcome_source"].unique()) == {"simulated"}
    assert abs((actions["group_name"] == "treatment").sum() - n // 2) <= 1

    ab = analyze_ab_test(actions)
    assert ab["outcome_source"] == "simulated"
    assert ab["ci_95_low"] <= ab["diff_treatment_minus_control"] <= ab["ci_95_high"]
    assert 0.0 <= ab["p_value"] <= 1.0


@pytest.mark.unit
def test_simulation_is_unbiased_over_many_seeds() -> None:
    rng = np.random.default_rng(11)
    n = 600
    df = pd.DataFrame(
        {
            "account_id": [f"ACC-{i:04d}" for i in range(n)],
            "late_invoices_90d": rng.integers(0, 3, size=n),
            "open_tickets": rng.integers(0, 3, size=n),
            "company_size": rng.choice(["startup", "smb", "enterprise"], size=n),
            "churned_next_90d": (rng.random(n) < 0.16).astype(int),
        }
    )
    bias = check_simulation_bias(df, n_seeds=100)
    assert abs(bias["bias"]) < 0.015
