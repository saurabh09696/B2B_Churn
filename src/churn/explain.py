"""Model explanation utilities (pre-calibration scores; NOT causal claims).

- XGBoost: uses SHAP TreeExplainer on the underlying fitted Booster/XGBClassifier.
- Logistic Regression: uses exact preprocessed log-odds contributions (feature * coef).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DRIVER_DISCLAIMER = "model_score_driver_not_causal"


def _format_driver_row(
    feature_names: np.ndarray | list[str],
    impacts: np.ndarray,
    top_n: int,
) -> list[dict[str, Any]]:
    top_idx = np.argsort(-np.abs(impacts))[:top_n]
    return [
        {
            "feature": str(feature_names[j]),
            "impact": round(float(impacts[j]), 4),
            "direction": "increases_risk" if impacts[j] > 0 else "reduces_risk",
            "note": DRIVER_DISCLAIMER,
        }
        for j in top_idx
    ]


def explain_predictions(
    base_pipeline: Pipeline,
    X: pd.DataFrame,
    *,
    model_family: str,
    top_n: int = 3,
) -> list[list[dict[str, Any]]]:
    """Compute top-N per-account score drivers from the underlying pre-calibrated model."""
    if X.empty:
        return []

    preprocessor: ColumnTransformer = base_pipeline.named_steps["preprocessor"]
    clf = base_pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()

    if model_family == "logreg_baseline" or isinstance(clf, LogisticRegression):
        contribs = X_trans * clf.coef_[0]
    else:
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_trans)
        # Handle binary list output [class0, class1] vs 2D/3D ndarray across SHAP versions.
        if isinstance(raw_shap, list):
            contribs = np.asarray(raw_shap[-1], dtype=float)
        else:
            arr = np.asarray(raw_shap, dtype=float)
            contribs = arr[:, :, -1] if arr.ndim == 3 else arr

    return [
        _format_driver_row(feature_names, contribs[i], top_n=top_n)
        for i in range(contribs.shape[0])
    ]
