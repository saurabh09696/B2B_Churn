"""Typed configuration for the synthetic B2B SaaS data generator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from churn.settings import AppConfig, load_app_config


@dataclass(frozen=True)
class GeneratorConfig:
    n_accounts: int
    seed: int
    start_date: date
    end_date: date
    missing_industry_rate: float
    target_churn_rate_min: float
    target_churn_rate_max: float
    # Some accounts signed up before start_date so early 2024 snapshots have >=91 days history.
    earliest_signup_date: date = date(2022, 6, 1)
    latest_signup_date: date = date(2025, 6, 15)
    plan_change_rate: float = 0.16
    late_ticket_defect_rate: float = 0.12

    @classmethod
    def from_app_config(
        cls,
        scale: str = "thin",
        seed: int | None = None,
        app_config: AppConfig | None = None,
    ) -> GeneratorConfig:
        cfg = app_config or load_app_config()
        if scale not in cfg.generator.scales:
            valid = ", ".join(sorted(cfg.generator.scales))
            raise ValueError(f"Unknown scale '{scale}'. Choose one of: {valid}.")
        return cls(
            n_accounts=cfg.generator.scales[scale],
            seed=cfg.random_seed if seed is None else seed,
            start_date=cfg.generator.start_date,
            end_date=cfg.generator.end_date,
            missing_industry_rate=cfg.generator.missing_industry_rate,
            target_churn_rate_min=cfg.generator.target_churn_rate_min,
            target_churn_rate_max=cfg.generator.target_churn_rate_max,
        )
