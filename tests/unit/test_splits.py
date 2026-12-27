"""Unit tests for time-based splits and label-window overlap guards."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from churn.settings import SplitWindow, load_app_config
from churn.splits import (
    assert_no_label_window_overlap,
    describe_split_boundaries,
    split_by_time,
    summarize_splits,
)


@pytest.mark.unit
def test_configured_splits_have_no_label_overlap() -> None:
    cfg = load_app_config()
    assert_no_label_window_overlap(cfg.splits, horizon_days=cfg.features.horizon_days)
    info = describe_split_boundaries(cfg.splits, horizon_days=cfg.features.horizon_days)
    assert info["separate_snapshot_months"] is True
    assert info["val_cal_label_overlap_days"] == 59


@pytest.mark.unit
def test_val_cal_same_snapshot_month_raises_error() -> None:
    bad_splits = {
        "validation": SplitWindow(start=date(2025, 2, 28), end=date(2025, 2, 28)),
        "calibration": SplitWindow(start=date(2025, 2, 28), end=date(2025, 2, 28)),
    }
    with pytest.raises(ValueError, match="separate snapshot windows"):
        assert_no_label_window_overlap(bad_splits, horizon_days=90)


@pytest.mark.unit
def test_overlapping_splits_raise_error() -> None:
    bad_splits = {
        "train": SplitWindow(start=date(2024, 3, 31), end=date(2024, 12, 31)),
        "validation": SplitWindow(start=date(2025, 2, 28), end=date(2025, 2, 28)),
    }
    with pytest.raises(ValueError, match="Label-window overlap"):
        assert_no_label_window_overlap(bad_splits, horizon_days=90)


@pytest.mark.unit
def test_split_by_time_routes_rows_accurately() -> None:
    df = pd.DataFrame(
        {
            "account_id": ["A1", "A2", "A3", "A4", "A5"],
            "snapshot_date": [
                date(2024, 6, 30),   # train
                date(2025, 1, 31),   # gap -> excluded
                date(2025, 2, 28),   # validation
                date(2025, 3, 31),   # calibration
                date(2025, 7, 31),   # test
            ],
            "churned_next_90d": [0, 0, 1, 0, 1],
        }
    )
    splits = split_by_time(df)
    summary = summarize_splits(splits)
    assert summary["train"]["rows"] == 1
    assert summary["validation"]["rows"] == 1
    assert summary["calibration"]["rows"] == 1
    assert summary["test"]["rows"] == 1
