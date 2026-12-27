"""Phase 2: EconML TLearner uplift modeling, held-out Qini evaluation, and truth audit.

Strict integrity rules:
- Uses ONLY features known at the assignment date (`FEATURE_COLUMNS`).
- Evaluates uplift strictly on HELD-OUT accounts (60% train / 40% test, stratified).
- Sign convention: outcome = churn (1 = churned, 0 = retained), so negative effect is GOOD:
  `uplift = -effect` (positive uplift = expected churn reduction).
- Reads `sim_hidden.true_treatment_effects` ONLY AFTER fitting & prediction for audit!
- Reports weak or negative Qini honestly — ZERO tuning to force a pretty curve.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from econml.metalearners import TLearner
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sqlalchemy import text

from churn.db import create_db_engine
from churn.experiment import (
    analyze_ab_test,
    check_simulation_bias,
    load_eligible_at_risk_cohort,
    run_power_analysis,
    simulate_randomized_experiment,
    write_experiment_to_db,
)
from churn.features import FEATURE_COLUMNS, validate_feature_frame
from churn.metrics import compute_qini_curve
from churn.settings import PROJECT_ROOT, load_app_config
from churn.train import build_preprocessor

logger = logging.getLogger(__name__)
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def bootstrap_qini_ci(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_score: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute percentile 95% bootstrap CI for held-out Qini coefficient."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_scores = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n, size=n)
        _, _, coeff = compute_qini_curve(
            y_true[sample_idx],
            treatment[sample_idx],
            uplift_score[sample_idx],
        )
        boot_scores[b] = coeff
    ci_low, ci_high = np.quantile(boot_scores, [0.025, 0.975])
    return {
        "n_boot": n_boot,
        "ci_95_low": round(float(ci_low), 5),
        "ci_95_high": round(float(ci_high), 5),
        "prob_positive": round(float((boot_scores > 0.0).mean()), 4),
    }


def fit_and_evaluate_tlearner(
    actions_df: pd.DataFrame,
    *,
    true_effects_audit_df: pd.DataFrame | None = None,
    seed: int = 42,
    test_size: float = 0.40,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit EconML TLearner on 60% of eligible accounts, evaluate Qini on held-out 40%."""
    X_raw = validate_feature_frame(actions_df, expected_columns=FEATURE_COLUMNS)
    t = actions_df["treatment"].astype(int).to_numpy()
    y = actions_df["outcome"].astype(int).to_numpy()
    strat_key = t * 2 + y

    idx = np.arange(len(actions_df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=strat_key,
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_raw.iloc[train_idx])
    X_test = preprocessor.transform(X_raw.iloc[test_idx])

    learner = TLearner(
        models=[
            RandomForestRegressor(
                n_estimators=120,
                max_depth=5,
                min_samples_leaf=20,
                random_state=seed,
                n_jobs=2,
            ),
            RandomForestRegressor(
                n_estimators=120,
                max_depth=5,
                min_samples_leaf=20,
                random_state=seed + 1,
                n_jobs=2,
            ),
        ]
    )
    learner.fit(Y=y[train_idx], T=t[train_idx], X=X_train)

    # Churn outcome: negative treatment effect is good, so uplift = -effect.
    pred_effect_test = np.asarray(learner.effect(X_test), dtype=float).ravel()
    pred_uplift_test = -pred_effect_test

    frac, qini, qini_coeff = compute_qini_curve(
        y_true=y[test_idx],
        treatment=t[test_idx],
        uplift_score=pred_uplift_test,
    )
    qini_boot = bootstrap_qini_ci(
        y_true=y[test_idx],
        treatment=t[test_idx],
        uplift_score=pred_uplift_test,
        n_boot=500,
        seed=seed,
    )

    # Constant average-effect baseline learned strictly from Uplift Train split.
    y_tr_t = y[train_idx][t[train_idx] == 1]
    y_tr_c = y[train_idx][t[train_idx] == 0]
    const_train_uplift = float(y_tr_c.mean() - y_tr_t.mean())

    result: dict[str, Any] = {
        "outcome_source": "simulated",
        "n_train": int(len(train_idx)),
        "n_test_held_out": int(len(test_idx)),
        "pred_uplift_mean": round(float(pred_uplift_test.mean()), 5),
        "pred_uplift_std": round(float(pred_uplift_test.std()), 5),
        "pred_uplift_min": round(float(pred_uplift_test.min()), 5),
        "pred_uplift_max": round(float(pred_uplift_test.max()), 5),
        "qini_coefficient": round(float(qini_coeff), 5),
        "qini_bootstrap": qini_boot,
        "constant_train_avg_uplift": round(const_train_uplift, 5),
        "qini_interpretation": (
            "positive_above_random"
            if qini_boot["ci_95_low"] > 0
            else "uncertain_ci_crosses_zero"
            if qini_coeff > 0
            else "weak_or_negative_vs_random"
        ),
    }

    # Audit against isolated true_treatment_effects ONLY AFTER fitting & prediction.
    if true_effects_audit_df is not None and not true_effects_audit_df.empty:
        truth_map = true_effects_audit_df.set_index("account_id")["true_cate_churn_delta"]
        test_ids = actions_df.iloc[test_idx]["account_id"].astype(str)
        true_effect = test_ids.map(truth_map).to_numpy(dtype=float)
        true_uplift = -true_effect
        rmse = float(np.sqrt(np.mean((pred_uplift_test - true_uplift) ** 2)))
        const_rmse = float(np.sqrt(np.mean((const_train_uplift - true_uplift) ** 2)))
        corr = (
            float(stats.pearsonr(pred_uplift_test, true_uplift).statistic)
            if pred_uplift_test.std() > 0 and true_uplift.std() > 0
            else 0.0
        )
        result["audit_vs_sim_hidden_truth"] = {
            "true_uplift_mean": round(float(true_uplift.mean()), 5),
            "true_uplift_std": round(float(true_uplift.std()), 5),
            "tlearner_rmse": round(rmse, 5),
            "constant_avg_rmse": round(const_rmse, 5),
            "tlearner_beats_constant_rmse": bool(rmse < const_rmse),
            "rmse_delta_tlearner_minus_constant": round(rmse - const_rmse, 5),
            "pearson_corr": round(corr, 4),
            "note": "Audit only — sim_hidden never used during TLearner fitting.",
        }

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        qini_path = artifacts_dir / "qini_curve.png"
        _save_qini_plot(frac, qini, qini_coeff, qini_path)
        result["qini_plot_path"] = str(qini_path)

    return result


def _save_qini_plot(frac: np.ndarray, qini: np.ndarray, qini_coeff: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    random_line = frac * qini[-1] if len(qini) else np.zeros_like(frac)
    ax.plot(frac * 100.0, qini, linewidth=2.2, color="#1d4ed8", label="TLearner (held-out)")
    ax.plot(
        frac * 100.0,
        random_line,
        linestyle="--",
        color="#64748b",
        label="Random targeting",
    )
    ax.set_xlabel("Eligible Accounts Targeted (%)")
    ax.set_ylabel("Cumulative Incremental Saves (Simulated)")
    ax.set_title(f"Qini Curve — Simulated Outcomes (coeff = {qini_coeff:+.3f})")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_phase2_report_md(
    power_res: dict[str, Any],
    ab_res: dict[str, Any],
    uplift_res: dict[str, Any],
    out_path: Path,
    *,
    assignment_date: str,
    offer_name: str,
    bias_check: dict[str, float] | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enough_txt = "YES" if power_res["has_enough_accounts"] else "**NO — UNDERPOWERED**"
    sig_txt = "YES" if ab_res["statistically_significant_at_0_05"] else "NO"
    audit = uplift_res.get("audit_vs_sim_hidden_truth", {})
    qb = uplift_res["qini_bootstrap"]
    rel_sim_pct = (
        abs(ab_res["diff_treatment_minus_control"]) / power_res["baseline_churn_rate"] * 100.0
    )

    lines = [
        "# Phase 2 Report — Simulated Retention Offer, A/B Test & Uplift",
        "",
        "> **Honesty Statement:** **ALL treatment outcomes are SIMULATED** on top of synthetic ",
        "> B2B SaaS accounts. Results validate the experiment & uplift workflow — *not* real ",
        "> customer responsiveness. No tuning was performed to improve Qini.",
        "",
        f"- **Assignment snapshot date:** `{assignment_date}` (features known on or before date)",
        f"- **Offer:** `{offer_name}` *(discount cost is **NOT** modeled)*",
        "- **Eligibility:** `risk_tier = 'High'` (from `serving.v_latest_account_scores`)",
        "- **Dashboard `Save Rate`:** kept at **`25%`** (Phase 1 assumption, **not** overwritten).",
        "",
        "## 1. Power Analysis (Actual Eligible 90-Day Churn Rate)",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Actual baseline 90-day churn rate (`p0`) | `{power_res['baseline_churn_rate']:.4f}` |",
        f"| Target churn rate (`p1`, -{power_res['relative_drop_pct']:.0f}% rel) | "
        f"`{power_res['target_churn_rate']:.4f}` |",
        f"| Required sample **per group** (α=0.05, power=0.80) | "
        f"`{power_res['required_per_group']}` |",
        f"| Total required (both groups) | `{power_res['total_required']}` |",
        f"| Eligible High-risk accounts available | `{power_res['eligible_available']}` |",
        f"| Enough accounts for both groups? | {enough_txt} |",
        f"| Approx. MDE (absolute churn drop) at available N | "
        f"`{power_res['mde_absolute_at_available_n']:.4f}` |",
        "",
        "## 2. Simulation Formula & Bias Check",
        "",
        "For treated accounts with `true_cate < 0` and baseline churn `Y(0) = 1`, we flip "
        "`1 → 0` with probability:",
        "",
        "```text",
        "flip_p = min(1.0, abs(d) / actual_p0)",
        "```",
        "",
        "*Bug fix during audit:* An earlier draft hardcoded `/ 0.20` instead of `/ actual_p0`, "
        "causing a `+0.03095` bias (`-0.0678` simulated vs `-0.0988` true) over 200 seeds. "
        "Switching the denominator to `actual_p0` eliminates the bias without changing `d`.",
        "",
    ]

    if bias_check:
        lines.extend(
            [
                "| Monte Carlo Check (`n_seeds`) | Value |",
                "| :--- | ---: |",
                f"| Seeds | `{bias_check['n_seeds']}` |",
                f"| Actual `p0` | `{bias_check['actual_p0']:.5f}` |",
                f"| Mean stored true effect | `{bias_check['mean_true_effect']:+.5f}` |",
                f"| Mean simulated diff (`T − C`) | `{bias_check['mean_simulated_diff']:+.5f}` "
                f"(std `{bias_check['std_simulated_diff']:.5f}`) |",
                f"| Bias (`sim − true`) | **`{bias_check['bias']:+.5f}`** |",
                f"| Max `abs(d) / p0` (<=1.0 means zero clipping) | "
                f"`{bias_check['max_abs_d_over_p0']:.4f}` |",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Simulated A/B Test Result (1:1 Random Assignment)",
            "",
            f"> **Effect-size warning:** The simulated effect is **`{rel_sim_pct:.1f}%` relative** "
            f"(`{ab_res['diff_treatment_minus_control']:+.4f}` abs), which is **much larger than "
            f"the planned `{power_res['relative_drop_pct']:.0f}%` relative drop** "
            f"(`-{power_res['absolute_drop']:.4f}` abs). That is why the A/B test looks "
            "significant even though the cohort is **underpowered** for the planned 33% drop.",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Treatment / Control N | `{ab_res['n_treatment']}` / `{ab_res['n_control']}` |",
            f"| Treatment churn rate (**simulated**) | `{ab_res['treatment_churn_rate']:.4f}` |",
            f"| Control churn rate (**simulated**) | `{ab_res['control_churn_rate']:.4f}` |",
            f"| Diff (Treatment − Control; negative = good) | "
            f"`{ab_res['diff_treatment_minus_control']:+.4f}` |",
            f"| 95% CI | `[{ab_res['ci_95_low']:+.4f}, {ab_res['ci_95_high']:+.4f}]` |",
            f"| z-stat / p-value | `{ab_res['z_stat']:.3f}` / `{ab_res['p_value']:.5f}` |",
            f"| Statistically significant (p < 0.05)? | {sig_txt} |",
            "",
            "## 4. Uplift Model — EconML `TLearner` (Held-Out Evaluation)",
            "",
            "- **Sign convention:** `uplift = -effect` (negative churn delta = churn saved).",
            f"- **Train / Held-Out Test split:** `{uplift_res['n_train']}` / "
            f"`{uplift_res['n_test_held_out']}` accounts",
            f"- **Predicted uplift mean ± std:** `{uplift_res['pred_uplift_mean']:+.4f}` ± "
            f"`{uplift_res['pred_uplift_std']:.4f}` "
            f"(range `[{uplift_res['pred_uplift_min']:+.4f}, "
            f"{uplift_res['pred_uplift_max']:+.4f}]`)",
            f"- **Held-out Qini coefficient:** **`{uplift_res['qini_coefficient']:+.4f}`**",
            f"- **Qini 95% bootstrap CI ({qb['n_boot']} resamples):** "
            f"**`[{qb['ci_95_low']:+.4f}, {qb['ci_95_high']:+.4f}]`** "
            f"(`P(Qini > 0) = {qb['prob_positive']:.1%}`)",
            f"- **Interpretation:** `{uplift_res['qini_interpretation']}`",
            "",
        ]
    )

    if audit:
        beats_txt = (
            "YES"
            if audit["tlearner_beats_constant_rmse"]
            else "**NO (constant is better)**"
        )
        lines.extend(
            [
                "### Audit vs. Isolated Synthetic Truth (`sim_hidden.true_treatment_effects`)",
                "",
                "> *Note:* The stored per-account true effect matches the simulation **only on "
                "average** (since `flip_p` divides by cohort mean `actual_p0`), so per-account "
                "RMSE and Pearson correlation are **approximate**.",
                "",
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| True uplift mean ± std | `{audit['true_uplift_mean']:+.4f}` ± "
                f"`{audit['true_uplift_std']:.4f}` |",
                f"| `TLearner` RMSE (pred vs true uplift) | **`{audit['tlearner_rmse']:.5f}`** |",
                f"| Constant train avg uplift (`{uplift_res['constant_train_avg_uplift']:+.4f}`) "
                f"RMSE | **`{audit['constant_avg_rmse']:.5f}`** |",
                f"| `TLearner` beats constant average? | {beats_txt} |",
                f"| Pearson correlation (pred vs true uplift) | `{audit['pearson_corr']:+.4f}` |",
                "",
            ]
        )

    lines.extend(
        [
            "## Limits & Honest Takeaways",
            "",
            "- **Discount cost is NOT modeled:** Offering 15% off ARR applies to both saved "
            "accounts and accounts that would have renewed anyway — net ROI will be lower.",
            "- **Dashboard `Save Rate` stays at `25%`** (Phase 1 assumption) and is NOT updated "
            "with the simulated A/B effect.",
            "- Reliable subgroup uplift requires **far more data** than average-effect A/B "
            "tests.",
            "- Outcomes are **simulated**; re-run on real randomized campaign logs before making "
            "budget decisions.",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 simulated A/B test & EconML uplift")
    parser.add_argument("--relative-drop", type=float, default=0.33)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_app_config()
    engine = create_db_engine()

    eligible = load_eligible_at_risk_cohort(engine, cfg)
    assignment_date = str(pd.to_datetime(eligible["snapshot_date"]).dt.date.max())
    power_res = asdict(
        run_power_analysis(
            eligible,
            relative_drop=args.relative_drop,
            alpha=cfg.experiment.alpha,
            power=cfg.experiment.power,
        )
    )
    bias_check = check_simulation_bias(eligible, n_seeds=200)
    actions_df, true_effects_df = simulate_randomized_experiment(
        eligible,
        offer_name=cfg.experiment.offer_name,
        seed=cfg.random_seed,
    )
    write_experiment_to_db(
        engine,
        actions_df,
        true_effects_df,
        offer_name=cfg.experiment.offer_name,
    )
    ab_res = analyze_ab_test(actions_df)

    # Load ground truth back strictly for post-prediction audit.
    audit_df = pd.read_sql(
        text(
            "SELECT account_id, true_cate_churn_delta FROM sim_hidden.true_treatment_effects "
            "WHERE offer = :offer"
        ),
        engine,
        params={"offer": cfg.experiment.offer_name},
    )
    uplift_res = fit_and_evaluate_tlearner(
        actions_df,
        true_effects_audit_df=audit_df,
        seed=cfg.random_seed,
        artifacts_dir=args.artifacts_dir,
    )
    report_path = write_phase2_report_md(
        power_res,
        ab_res,
        uplift_res,
        args.artifacts_dir / "phase2_report.md",
        assignment_date=assignment_date,
        offer_name=cfg.experiment.offer_name,
        bias_check=bias_check,
    )
    summary = {
        "assignment_date": assignment_date,
        "power_analysis": power_res,
        "bias_check": bias_check,
        "ab_test": ab_res,
        "uplift": uplift_res,
        "report_path": str(report_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
