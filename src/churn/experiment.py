"""Phase 2: Power analysis, simulated retention offer assignment, and A/B test CI analysis.

Rules:
- Power analysis uses the ACTUAL 90-day baseline churn rate of eligible accounts (NOT 30%).
- Explicitly checks whether enough accounts exist for BOTH treatment and control groups.
- ALL treatment outcomes are explicitly labeled as SIMULATED.
- True heterogeneous treatment effects are written strictly to `sim_hidden.true_treatment_effects`
  (NEVER read by modeling or training code).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import Engine, text
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from churn.settings import AppConfig, load_app_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PowerAnalysisResult:
    baseline_churn_rate: float
    target_churn_rate: float
    absolute_drop: float
    relative_drop_pct: float
    alpha: float
    power: float
    required_per_group: int
    total_required: int
    eligible_available: int
    has_enough_accounts: bool
    mde_absolute_at_available_n: float


def compute_required_sample_per_group(
    baseline_rate: float,
    target_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Two-sided two-proportion z-test sample size per group (balanced 1:1)."""
    if not (0.0 < target_rate < baseline_rate < 1.0):
        raise ValueError(
            f"Require 0 < target_rate < baseline_rate < 1; got {target_rate}, {baseline_rate}"
        )
    effect_size = abs(proportion_effectsize(baseline_rate, target_rate))
    n_per_group = NormalIndPower().solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )
    return int(math.ceil(n_per_group))


def compute_mde_absolute(
    baseline_rate: float,
    n_per_group: int,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Approximate minimum detectable absolute churn-rate reduction given n per group."""
    if n_per_group <= 1:
        return 1.0
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    # Conservative approximation around p0 * (1 - p0).
    se_diff = math.sqrt(2.0 * baseline_rate * (1.0 - baseline_rate) / n_per_group)
    return float((z_alpha + z_beta) * se_diff)


def run_power_analysis(
    eligible_df: pd.DataFrame,
    *,
    relative_drop: float = 0.33,
    alpha: float = 0.05,
    power: float = 0.80,
    outcome_col: str = "churned_next_90d",
) -> PowerAnalysisResult:
    """Run power analysis using the ACTUAL 90-day churn rate of eligible accounts."""
    if eligible_df.empty:
        raise ValueError("Eligible account DataFrame is empty.")

    actual_p0 = float(eligible_df[outcome_col].mean())
    if not (0.0 < actual_p0 < 1.0):
        raise ValueError(f"Eligible baseline churn rate must be in (0, 1); got {actual_p0}")

    target_p1 = max(0.001, actual_p0 * (1.0 - relative_drop))
    req_per_group = compute_required_sample_per_group(
        actual_p0, target_p1, alpha=alpha, power=power
    )
    n_avail = int(len(eligible_df))
    mde_abs = compute_mde_absolute(actual_p0, n_avail // 2, alpha=alpha, power=power)

    return PowerAnalysisResult(
        baseline_churn_rate=round(actual_p0, 5),
        target_churn_rate=round(target_p1, 5),
        absolute_drop=round(actual_p0 - target_p1, 5),
        relative_drop_pct=round(relative_drop * 100.0, 1),
        alpha=alpha,
        power=power,
        required_per_group=req_per_group,
        total_required=req_per_group * 2,
        eligible_available=n_avail,
        has_enough_accounts=(n_avail >= req_per_group * 2),
        mde_absolute_at_available_n=round(mde_abs, 5),
    )


def compute_true_heterogeneous_effects(eligible_df: pd.DataFrame) -> np.ndarray:
    """Define a realistic, fixed heterogeneous churn-delta rule (negative = reduces churn).

    Fixed a priori without tuning against Qini results.
    """
    late_inv = pd.to_numeric(eligible_df["late_invoices_90d"], errors="coerce").fillna(0).to_numpy()
    open_tkt = pd.to_numeric(eligible_df["open_tickets"], errors="coerce").fillna(0).to_numpy()
    size = eligible_df["company_size"].astype(str).to_numpy()

    # Accounts with payment/support friction respond more to a targeted retention offer;
    # enterprise accounts respond modestly less to a standard discount.
    delta = np.full(len(eligible_df), -0.025, dtype=float)
    delta -= 0.055 * (late_inv >= 1).astype(float)
    delta -= 0.035 * (open_tkt >= 1).astype(float)
    delta += 0.020 * (size == "enterprise").astype(float)
    return np.clip(delta, -0.18, 0.02)


def simulate_randomized_experiment(
    eligible_df: pd.DataFrame,
    *,
    offer_name: str,
    seed: int = 42,
    outcome_col: str = "churned_next_90d",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign 1:1 treatment/control at random and simulate outcomes (explicitly labeled!).

    Returns:
        actions_df: safe experiment log for `serving.retention_actions` + modeling
        true_effects_df: isolated ground truth for `sim_hidden.true_treatment_effects` ONLY
    """
    rng = np.random.default_rng(seed)
    n = len(eligible_df)
    perm = rng.permutation(n)
    is_treatment = np.zeros(n, dtype=int)
    is_treatment[perm[: n // 2]] = 1

    true_cate = compute_true_heterogeneous_effects(eligible_df)
    base_outcome = eligible_df[outcome_col].astype(int).to_numpy()

    # Simulate counterfactual outcomes cleanly:
    # - Control keeps observed baseline churn outcome.
    # - For d < 0, flip churn 1 -> 0 with exact unbiased probability:
    #       flip_p = min(1.0, abs(d) / actual_p0)
    #   so E[sim_outcome | T=1] - E[sim_outcome | T=0] == mean(d) when |d| <= actual_p0.
    #   (Fixes earlier hardcoded 0.20 denominator, which had +3.1 pp bias at p0=0.135.)
    actual_p0 = float(base_outcome.mean())
    if actual_p0 <= 0.0:
        raise ValueError("Cannot simulate churn reduction when baseline churn rate is 0.")

    sim_outcome = base_outcome.copy()
    for i in range(n):
        if is_treatment[i] == 1:
            d = true_cate[i]
            if d < 0.0 and base_outcome[i] == 1:
                flip_p = min(1.0, abs(d) / actual_p0)
                if rng.random() < flip_p:
                    sim_outcome[i] = 0
            elif d > 0.0 and base_outcome[i] == 0 and rng.random() < d:
                sim_outcome[i] = 1

    actions_df = eligible_df.copy().reset_index(drop=True)
    actions_df["group_name"] = np.where(is_treatment == 1, "treatment", "control")
    actions_df["treatment"] = is_treatment
    actions_df["offer"] = offer_name
    actions_df["outcome"] = sim_outcome
    actions_df["outcome_source"] = "simulated"

    true_effects_df = pd.DataFrame(
        {
            "account_id": actions_df["account_id"].astype(str),
            "offer": offer_name,
            "true_cate_churn_delta": np.round(true_cate, 6),
            "seed": seed,
        }
    )
    return actions_df, true_effects_df


def check_simulation_bias(
    eligible_df: pd.DataFrame,
    *,
    n_seeds: int = 200,
    outcome_col: str = "churned_next_90d",
) -> dict[str, float]:
    """Verify over many seeds that average simulated diff matches mean stored true effect."""
    base_y = eligible_df[outcome_col].astype(int).to_numpy()
    actual_p0 = float(base_y.mean())
    true_d = compute_true_heterogeneous_effects(eligible_df)
    mean_true_d = float(true_d.mean())
    n = len(eligible_df)

    diffs: list[float] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(1000 + s)
        perm = rng.permutation(n)
        tr = np.zeros(n, dtype=int)
        tr[perm[: n // 2]] = 1
        out = base_y.copy()
        for i in range(n):
            if tr[i] == 1 and true_d[i] < 0.0 and base_y[i] == 1:
                if rng.random() < min(1.0, abs(true_d[i]) / actual_p0):
                    out[i] = 0
            elif tr[i] == 1 and true_d[i] > 0.0 and base_y[i] == 0 and rng.random() < true_d[i]:
                out[i] = 1
        diffs.append(float(out[tr == 1].mean() - out[tr == 0].mean()))

    arr = np.asarray(diffs, dtype=float)
    mean_sim = float(arr.mean())
    return {
        "n_seeds": n_seeds,
        "actual_p0": round(actual_p0, 5),
        "mean_true_effect": round(mean_true_d, 5),
        "mean_simulated_diff": round(mean_sim, 5),
        "std_simulated_diff": round(float(arr.std()), 5),
        "bias": round(mean_sim - mean_true_d, 5),
        "max_abs_d_over_p0": round(float(np.max(np.abs(true_d[true_d < 0])) / actual_p0), 4),
    }


def analyze_ab_test(actions_df: pd.DataFrame) -> dict[str, Any]:
    """Compute A/B test difference in churn rates (treatment - control) with 95% CI."""
    t_out = actions_df.loc[actions_df["group_name"] == "treatment", "outcome"].astype(float)
    c_out = actions_df.loc[actions_df["group_name"] == "control", "outcome"].astype(float)
    n_t, n_c = len(t_out), len(c_out)
    p_t, p_c = float(t_out.mean()), float(c_out.mean())
    diff = p_t - p_c  # Negative = churn reduction (good!)

    se = math.sqrt(p_t * (1.0 - p_t) / n_t + p_c * (1.0 - p_c) / n_c)
    z_crit = float(stats.norm.ppf(0.975))
    ci_low, ci_high = diff - z_crit * se, diff + z_crit * se
    z_stat = diff / se if se > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    return {
        "outcome_source": "simulated",
        "n_treatment": int(n_t),
        "n_control": int(n_c),
        "treatment_churn_rate": round(p_t, 5),
        "control_churn_rate": round(p_c, 5),
        "diff_treatment_minus_control": round(diff, 5),
        "estimated_avg_uplift_saved": round(-diff, 5),
        "ci_95_low": round(ci_low, 5),
        "ci_95_high": round(ci_high, 5),
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 5),
        "statistically_significant_at_0_05": bool(p_val < 0.05),
    }


def write_experiment_to_db(
    engine: Engine,
    actions_df: pd.DataFrame,
    true_effects_df: pd.DataFrame,
    *,
    offer_name: str,
) -> None:
    """Persist simulated assignments to serving.retention_actions and truth to sim_hidden.*."""
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM serving.retention_actions WHERE offer = :offer"),
            {"offer": offer_name},
        )
        conn.execute(
            text("DELETE FROM sim_hidden.true_treatment_effects WHERE offer = :offer"),
            {"offer": offer_name},
        )
        action_rows = [
            {
                "account_id": str(r.account_id),
                "group_name": str(r.group_name),
                "offer": str(r.offer),
                "outcome": int(r.outcome),
            }
            for r in actions_df.itertuples(index=False)
        ]
        conn.execute(
            text(
                """
                INSERT INTO serving.retention_actions (account_id, group_name, offer, outcome)
                VALUES (:account_id, :group_name, :offer, :outcome)
                """
            ),
            action_rows,
        )
        truth_rows = [
            {
                "account_id": str(r.account_id),
                "offer": str(r.offer),
                "true_cate_churn_delta": float(r.true_cate_churn_delta),
                "seed": int(r.seed),
            }
            for r in true_effects_df.itertuples(index=False)
        ]
        conn.execute(
            text(
                """
                INSERT INTO sim_hidden.true_treatment_effects
                    (account_id, offer, true_cate_churn_delta, seed)
                VALUES (:account_id, :offer, :true_cate_churn_delta, :seed)
                """
            ),
            truth_rows,
        )


def load_eligible_at_risk_cohort(
    engine: Engine,
    app_config: AppConfig | None = None,
) -> pd.DataFrame:
    """Load eligible High-risk accounts at the latest scored snapshot with known features."""
    _ = app_config or load_app_config()
    sql = text(
        """
        SELECT
            f.*,
            s.risk_tier,
            s.churn_probability::float AS model_churn_probability
        FROM serving.v_latest_account_scores AS s
        JOIN marts.fct_account_monthly_features AS f
            ON f.account_id = s.account_id
           AND f.snapshot_date = s.snapshot_date
        WHERE s.risk_tier = 'High'
        ORDER BY f.account_id
        """
    )
    return pd.read_sql(sql, engine)
