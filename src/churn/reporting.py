"""Evaluation plots (PR curve, calibration curve) and honest Markdown test report generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless rendering safe for Windows shells & CI.

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve


def save_calibration_plot(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: Path,
    *,
    n_bins: int = 10,
    title: str = "Calibration Curve (90-Day Churn Probability)",
) -> Path:
    """Save reliability diagram comparing one or more calibrated probability arrays."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")

    for label, probs in model_probs.items():
        if len(np.unique(y_true)) < 2:
            continue
        frac_pos, mean_pred = calibration_curve(
            y_true, probs, n_bins=n_bins, strategy="quantile"
        )
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=label)

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Rate")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def save_pr_curve_plot(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: Path,
    *,
    title: str = "Precision-Recall Curve (90-Day Churn)",
) -> Path:
    """Save Precision-Recall curve plot with base churn rate reference line."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_rate = float(np.mean(y_true)) if len(y_true) else 0.0
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    for label, probs in model_probs.items():
        if len(np.unique(y_true)) < 2:
            continue
        precision, recall, _ = precision_recall_curve(y_true, probs)
        ax.plot(recall, precision, linewidth=2, label=label)

    ax.axhline(
        base_rate,
        linestyle="--",
        color="#64748b",
        label=f"Base churn rate ({base_rate:.1%})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def write_comparison_report_md(
    comparison: dict[str, Any],
    out_path: Path,
) -> Path:
    """Write a transparent Markdown report comparing LogReg baseline vs XGBoost challenger."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lr = comparison["candidates"]["logreg_baseline"]["validation_uncalibrated"]
    xgb = comparison["candidates"]["xgboost_challenger"]["validation_uncalibrated"]
    win_cal = comparison["winner_validation_calibrated"]
    selected = comparison["selected_model"]
    reason = comparison["selection_reason"]

    lines = [
        "# Churn Model Comparison Report",
        "",
        "> **Honesty Statement:** Data is **synthetic**. Results validate the pipeline,",
        "> calibration, and ranking methodology — *not* real-world predictive accuracy.",
        "",
        f"- **Selected model:** `{selected}`",
        "- **Selection basis:** **Uncalibrated Validation (Feb 2025) ONLY** "
        "(only winner calibrated on Mar 2025)",
        "- **Class weights / resampling:** `False` / `False`",
        f"- **Numeric rule (Validation only):** `xgb_pr_auc - lr_pr_auc >= "
        f"+{comparison['min_pr_auc_gain']:.4f}` AND `xgb_brier - lr_brier <= "
        f"{comparison['max_brier_degradation']:+.4f}`",
        f"- **Selection rationale:** {reason}",
        f"- **Random seed:** `{comparison['random_seed']}`",
        "",
        "## Validation Comparison (Uncalibrated — Feb 2025)",
        "",
        "| Metric | Logistic Regression | XGBoost Challenger |",
        "| :--- | ---: | ---: |",
        f"| Rows | {lr['n_rows']} | {xgb['n_rows']} |",
        f"| Base churn rate | {lr['base_churn_rate']:.4f} | {xgb['base_churn_rate']:.4f} |",
        f"| PR-AUC | {lr['pr_auc']:.4f} | {xgb['pr_auc']:.4f} |",
        f"| Precision@100 | {lr['precision_at_100']:.4f} | {xgb['precision_at_100']:.4f} |",
        f"| Recall@100 | {lr['recall_at_100']:.4f} | {xgb['recall_at_100']:.4f} |",
        f"| Brier score (lower = better) | {lr['brier_score']:.4f} | {xgb['brier_score']:.4f} |",
        "",
        "### Winner After Calibration (Mar 2025 `FrozenEstimator` → scored on Feb 2025)",
        f"- PR-AUC: `{win_cal['pr_auc']:.4f}` · Precision@100: `{win_cal['precision_at_100']:.4f}` "
        f"· Brier: `{win_cal['brier_score']:.4f}`",
        "",
    ]

    if "test_calibrated" in comparison:
        tm = comparison["test_calibrated"]
        lines.extend(
            [
                "## Untouched Test Set Results (Jun–Sep 2025, evaluated once)",
                "",
                "| Metric | Selected Model |",
                "| :--- | ---: |",
                f"| Rows | {tm['n_rows']} |",
                f"| Positives | {tm['n_positives']} |",
                f"| Base churn rate | {tm['base_churn_rate']:.4f} |",
                f"| PR-AUC | {tm['pr_auc']:.4f} |",
                f"| Precision@100 | {tm['precision_at_100']:.4f} |",
                f"| Recall@100 | {tm['recall_at_100']:.4f} |",
                f"| Brier score | {tm['brier_score']:.4f} |",
                "",
            ]
        )
        monthly = comparison.get("test_monthly_metrics", [])
        if monthly:
            lines.extend(
                [
                    "### Per-Month Test Breakdown (Jun–Sep 2025)",
                    "",
                    "| Snapshot Month | Rows | Positives | Base Rate | PR-AUC | "
                    "Precision@100 | Brier Score |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for m in monthly:
                lines.append(
                    f"| {m['snapshot_date']} | {m['n_rows']} | {m['n_positives']} | "
                    f"{m['base_churn_rate']:.4f} | {m['pr_auc']:.4f} | "
                    f"{m['precision_at_100']:.4f} | {m['brier_score']:.4f} |"
                )
            lines.append("")
    else:
        lines.extend(
            [
                "## Untouched Test Set",
                "",
                "Not evaluated in this run (`--evaluate-test` was omitted).",
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation Caveats",
            "",
            "- SHAP/linear driver explanations explain the **pre-calibration model score** "
            "and do **not** prove causation.",
            "- `save_rate` in Phase 1 EV ranking is an explicit **assumption** until Phase 2 "
            "A/B testing and uplift modeling run.",
            "- **Validation vs. Calibration split note:** Validation (`2025-02-28`) and "
            "Calibration (`2025-03-31`) use **strictly separate snapshot months**. "
            "However, their 90-day forward *label* windows overlap by **59 days "
            "(`2025-04-01` to `2025-05-29`)** per spec v1.0 (p. 6). Neither touches "
            "`train` (labels end `2025-02-28`) or `test` (labels start `2025-07-01`).",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
