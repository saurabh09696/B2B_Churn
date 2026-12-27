"""Pydantic v2 response schemas for the B2B Churn & Retention Analytics API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: str
    latest_snapshot_date: date | None = None
    latest_model_version: str | None = None
    scored_accounts: int = 0


class DriverItem(BaseModel):
    feature: str
    impact: float
    direction: Literal["increases_risk", "reduces_risk"]
    note: str = Field(
        default="model_score_driver_not_causal",
        description="SHAP/linear contribution to pre-calibration model score; not causal proof.",
    )


class AccountRiskResponse(BaseModel):
    account_id: str
    snapshot_date: date
    churn_probability: float = Field(ge=0.0, le=1.0)
    risk_tier: Literal["High", "Medium", "Low"]
    arr: float = Field(ge=0.0)
    expected_value: float
    top_drivers: list[DriverItem]
    model_version: str
    scored_at: datetime


class AtRiskListResponse(BaseModel):
    snapshot_date: date | None = None
    model_version: str | None = None
    save_rate_is_assumption: bool = True
    count: int
    accounts: list[AccountRiskResponse]
