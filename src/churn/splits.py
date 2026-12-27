"""Time-based train/validation/calibration/test split enforcement with overlap checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from churn.settings import AppConfig, SplitWindow, load_app_config


@dataclass(frozen=True)
class TimeSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame


def assert_no_label_window_overlap(
    splits: dict[str, SplitWindow],
    horizon_days: int = 90,
) -> None:
    """Enforce zero label-window overlap for critical leakage boundaries:

    1. `train` must finish its horizon before `validation`, `calibration`, and `test`.
    2. `validation` and `calibration` must finish their horizons before `test` starts.

    Note (project spec v1.0, p. 6): `validation` (Feb 2025) and `calibration` (Mar 2025)
    are adjacent post-training holdouts whose labels overlap during Apr-May 2025, so we
    do not block that specific pair — neither touches `train` or the untouched `test` set.
    """
    # Confirm validation and calibration use strictly separate snapshot months
    # (even though their forward 90-day label windows overlap Apr-May 2025 per spec p. 6).
    if "validation" in splits and "calibration" in splits:
        val_win = splits["validation"]
        cal_win = splits["calibration"]
        if val_win.start <= cal_win.end and cal_win.start <= val_win.end:
            raise ValueError(
                "Validation and calibration must use separate snapshot windows: "
                f"validation=({val_win.start}..{val_win.end}), "
                f"calibration=({cal_win.start}..{cal_win.end})."
            )

    required_disjoint_pairs = (
        ("train", "validation"),
        ("train", "calibration"),
        ("train", "test"),
        ("validation", "test"),
        ("calibration", "test"),
    )
    for prev_name, next_name in required_disjoint_pairs:
        if prev_name not in splits or next_name not in splits:
            continue
        prev_win = splits[prev_name]
        next_win = splits[next_name]
        prev_label_end = prev_win.end + timedelta(days=horizon_days)
        next_label_start = next_win.start + timedelta(days=1)
        if prev_label_end >= next_label_start:
            raise ValueError(
                f"Label-window overlap between '{prev_name}' (label ends {prev_label_end}) "
                f"and '{next_name}' (label starts {next_label_start})."
            )


def describe_split_boundaries(
    splits: dict[str, SplitWindow],
    horizon_days: int = 90,
) -> dict[str, object]:
    """Return human-readable summary of snapshot separation & val/cal label overlap."""
    val = splits["validation"]
    cal = splits["calibration"]
    val_label_start = val.start + timedelta(days=1)
    val_label_end = val.end + timedelta(days=horizon_days)
    cal_label_start = cal.start + timedelta(days=1)
    cal_label_end = cal.end + timedelta(days=horizon_days)
    overlap_start = max(val_label_start, cal_label_start)
    overlap_end = min(val_label_end, cal_label_end)
    overlap_days = max(0, (overlap_end - overlap_start).days + 1)
    overlap_window = (
        f"{overlap_start.isoformat()}..{overlap_end.isoformat()}" if overlap_days > 0 else "none"
    )
    return {
        "validation_snapshot": f"{val.start.isoformat()}..{val.end.isoformat()}",
        "calibration_snapshot": f"{cal.start.isoformat()}..{cal.end.isoformat()}",
        "separate_snapshot_months": val.end < cal.start or cal.end < val.start,
        "val_cal_label_overlap_days": overlap_days,
        "val_cal_label_overlap_window": overlap_window,
    }


def _filter_window(df: pd.DataFrame, win: SplitWindow) -> pd.DataFrame:
    snap_dates = pd.to_datetime(df["snapshot_date"]).dt.date
    mask = (snap_dates >= win.start) & (snap_dates <= win.end)
    return df.loc[mask].copy().reset_index(drop=True)


def split_by_time(
    df: pd.DataFrame,
    app_config: AppConfig | None = None,
) -> TimeSplits:
    """Split feature frame strictly by snapshot_date using configs/base.yaml windows."""
    cfg = app_config or load_app_config()
    if "snapshot_date" not in df.columns:
        raise ValueError("DataFrame must contain 'snapshot_date' for time-based splitting.")

    assert_no_label_window_overlap(cfg.splits, horizon_days=cfg.features.horizon_days)
    return TimeSplits(
        train=_filter_window(df, cfg.splits["train"]),
        validation=_filter_window(df, cfg.splits["validation"]),
        calibration=_filter_window(df, cfg.splits["calibration"]),
        test=_filter_window(df, cfg.splits["test"]),
    )


def summarize_splits(splits: TimeSplits) -> dict[str, dict[str, float | int | str]]:
    """Return compact diagnostics for each split (row count, date range, churn rate)."""
    summary: dict[str, dict[str, float | int | str]] = {}
    for name in ("train", "validation", "calibration", "test"):
        part = getattr(splits, name)
        if part.empty:
            summary[name] = {"rows": 0, "positives": 0, "base_churn_rate": 0.0}
            continue
        dates = pd.to_datetime(part["snapshot_date"]).dt.date
        min_d: date = dates.min()
        max_d: date = dates.max()
        positives = int(part["churned_next_90d"].sum()) if "churned_next_90d" in part else 0
        rate = float(part["churned_next_90d"].mean()) if "churned_next_90d" in part else 0.0
        summary[name] = {
            "rows": int(len(part)),
            "start": min_d.isoformat(),
            "end": max_d.isoformat(),
            "positives": positives,
            "base_churn_rate": round(rate, 4),
        }
    return summary
