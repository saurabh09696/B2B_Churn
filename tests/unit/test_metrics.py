"""Unit tests for churn evaluation metrics, calibration bins, and Qini curve."""

from __future__ import annotations

import numpy as np
import pytest

from churn.metrics import (
    compute_binary_metrics,
    compute_qini_curve,
    precision_recall_at_k,
    validate_probabilities,
)


@pytest.mark.unit
def test_validate_probabilities_rejects_out_of_bounds() -> None:
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        validate_probabilities(np.array([0.1, 1.05]))
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        validate_probabilities(np.array([-0.01, 0.5]))
    with pytest.raises(ValueError, match="NaN"):
        validate_probabilities(np.array([0.2, np.nan]))


@pytest.mark.unit
def test_precision_recall_at_k_and_binary_metrics() -> None:
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.6, 0.2, 0.1])
    p_k, r_k = precision_recall_at_k(y_true, y_prob, k=4)
    # Top 4 predictions are indices [0(1), 1(0), 2(1), 5(1)] -> 3/4 precision, 3/3 recall
    assert p_k == pytest.approx(0.75)
    assert r_k == pytest.approx(1.0)

    metrics = compute_binary_metrics(y_true, y_prob, top_k=4, n_bins=4)
    assert metrics["n_rows"] == 8
    assert metrics["n_positives"] == 3
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0


@pytest.mark.unit
def test_qini_curve_positive_for_good_uplift_ranking() -> None:
    # Treated responders have lower churn; ranking them first yields positive Qini coeff.
    y_true = np.array([0, 0, 1, 1, 1, 1, 0, 0])
    treatment = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    uplift = np.array([0.8, 0.7, 0.8, 0.7, 0.1, 0.05, 0.1, 0.05])
    frac, qini, coeff = compute_qini_curve(y_true, treatment, uplift)
    assert len(frac) == len(qini) == len(y_true)
    assert coeff > 0.0
