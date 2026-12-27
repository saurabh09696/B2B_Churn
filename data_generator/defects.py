"""Controlled, realistic data defects preserving foreign-key integrity."""

from __future__ import annotations

import numpy as np
import pandas as pd


def inject_missing_industry(
    accounts_df: pd.DataFrame,
    rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Randomly null out a small share of industry values (realistic CRM gap)."""
    df = accounts_df.copy()
    mask = rng.random(len(df)) < rate
    df.loc[mask, "industry"] = None
    return df


def inject_late_ticket_closures(
    tickets_df: pd.DataFrame,
    rate: float,
    end_date: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Delay resolution on a fraction of tickets while preserving resolved_at >= opened_at.

    Some delayed tickets stay open past `end_date` (represented as NULL/NaT).
    """
    if tickets_df.empty:
        return tickets_df.copy()

    df = tickets_df.copy()
    candidates = df["resolved_at"].notna()
    chosen = candidates & (rng.random(len(df)) < rate)
    n_chosen = int(chosen.sum())
    if n_chosen == 0:
        return df

    extra_days = rng.integers(21, 76, size=n_chosen)
    chosen_idx = df.index[chosen]
    new_resolved = pd.to_datetime(df.loc[chosen_idx, "resolved_at"]) + pd.to_timedelta(
        extra_days, unit="D"
    )
    leave_open = new_resolved > end_date
    df.loc[chosen_idx, "resolved_at"] = [
        None if is_open else ts.date()
        for is_open, ts in zip(leave_open, new_resolved, strict=True)
    ]
    return df
