"""Evaluation metrics for churn prediction, calibration, and Phase 2 uplift."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss


def validate_probabilities(y_prob: np.ndarray) -> np.ndarray:
    """Ensure predicted probabilities are finite and strictly within [0, 1]."""
    arr = np.asarray(y_prob, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Predicted probabilities contain NaN or infinite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(
            f"Predicted probabilities out of [0, 1] range: min={arr.min():.6f}, max={arr.max():.6f}"
        )
    return arr


def precision_recall_at_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int = 100,
) -> tuple[float, float]:
    """Compute Precision@K and Recall@K ranked descending by predicted probability."""
    yt = np.asarray(y_true, dtype=int)
    yp = validate_probabilities(y_prob)
    if len(yt) == 0 or k <= 0:
        return 0.0, 0.0
    k_eff = min(k, len(yt))
    top_idx = np.argsort(-yp, kind="mergesort")[:k_eff]
    tp_top = int(yt[top_idx].sum())
    total_pos = int(yt.sum())
    precision_k = tp_top / k_eff
    recall_k = (tp_top / total_pos) if total_pos > 0 else 0.0
    return float(precision_k), float(recall_k)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    top_k: int = 100,
    n_bins: int = 10,
) -> dict[str, object]:
    """Compute all spec-required churn evaluation metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = validate_probabilities(y_prob)
    base_rate = float(yt.mean()) if len(yt) else 0.0
    pr_auc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
    brier = float(brier_score_loss(yt, yp)) if len(yt) else 0.0
    p_at_k, r_at_k = precision_recall_at_k(yt, yp, k=top_k)

    if len(np.unique(yt)) > 1:
        frac_pos, mean_pred = calibration_curve(yt, yp, n_bins=n_bins, strategy="quantile")
        cal_bins = [
            {"mean_predicted": round(float(mp), 5), "fraction_positive": round(float(fp), 5)}
            for mp, fp in zip(mean_pred, frac_pos, strict=True)
        ]
    else:
        cal_bins = []

    return {
        "n_rows": int(len(yt)),
        "n_positives": int(yt.sum()),
        "base_churn_rate": round(base_rate, 5),
        "pr_auc": round(pr_auc, 5),
        f"precision_at_{top_k}": round(p_at_k, 5),
        f"recall_at_{top_k}": round(r_at_k, 5),
        "brier_score": round(brier, 5),
        "calibration_bins": cal_bins,
    }


def compute_monthly_metrics(
    snapshot_dates: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    top_k: int = 100,
) -> list[dict[str, object]]:
    """Compute churn metrics (incl. precision@K and Brier) separately for each snapshot month."""
    import pandas as pd

    frame = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(pd.Series(snapshot_dates)).dt.date,
            "y_true": np.asarray(y_true, dtype=int),
            "y_prob": validate_probabilities(y_prob),
        }
    )
    monthly: list[dict[str, object]] = []
    for snap, grp in frame.groupby("snapshot_date", sort=True):
        m = compute_binary_metrics(
            grp["y_true"].to_numpy(),
            grp["y_prob"].to_numpy(),
            top_k=top_k,
        )
        m.pop("calibration_bins", None)
        monthly.append({"snapshot_date": snap.isoformat(), **m})
    return monthly


def compute_qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Qini curve (x = fraction targeted, y = cumulative incremental saves) & AUQC.

    Here `y_true` is churn (1 = churned, 0 = retained) and `uplift_score` is expected
    churn *reduction* (`-treatment_effect`), so higher uplift_score is better.
    """
    yt = np.asarray(y_true, dtype=float)
    tr = np.asarray(treatment, dtype=int)
    sc = np.asarray(uplift_score, dtype=float)

    order = np.argsort(-sc, kind="mergesort")
    yt_ord = yt[order]
    tr_ord = tr[order]

    cum_n_t = np.cumsum(tr_ord == 1)
    cum_n_c = np.cumsum(tr_ord == 0)
    # Outcomes converted to retention (1 - churn) so positive curve = lives saved.
    ret_ord = 1.0 - yt_ord
    cum_ret_t = np.cumsum(ret_ord * (tr_ord == 1))
    cum_ret_c = np.cumsum(ret_ord * (tr_ord == 0))

    with np.errstate(divide="ignore", invalid="ignore"):
        qini = cum_ret_t - cum_ret_c * np.where(cum_n_c > 0, cum_n_t / cum_n_c, 0.0)
    qini = np.nan_to_num(qini, nan=0.0)
    frac = np.arange(1, len(yt) + 1) / len(yt)

    # Subtract random targeting baseline to get Qini coefficient (area above diagonal).
    random_line = frac * qini[-1] if len(qini) else np.zeros_like(frac)
    qini_coeff = float(np.trapezoid(qini - random_line, frac)) if len(qini) > 1 else 0.0
    return frac, qini, qini_coeff
