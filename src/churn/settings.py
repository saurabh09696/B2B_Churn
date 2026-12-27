"""Centralized configuration loader combining configs/base.yaml and .env secrets."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


class EnvSettings(BaseSettings):
    """Secret and environment-specific settings loaded from env / .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_host: str = Field(default="localhost", alias="DB_HOST")
    db_port: int = Field(default=5432, alias="DB_PORT")
    db_name: str = Field(default="churn", alias="DB_NAME")
    db_user: str = Field(default="churn", alias="DB_USER")
    db_password: SecretStr = Field(default=SecretStr(""), alias="DB_PASSWORD")
    app_env: str = Field(default="dev", alias="APP_ENV")
    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db", alias="MLFLOW_TRACKING_URI"
    )
    config_path: Path = Field(default=DEFAULT_CONFIG_PATH, alias="CONFIG_PATH")

    def build_sqlalchemy_url(self) -> str:
        """Build PostgreSQL psycopg2 URL without logging the password."""
        from urllib.parse import quote_plus

        password = quote_plus(self.db_password.get_secret_value())
        return (
            f"postgresql+psycopg2://{self.db_user}:{password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


class SchemaConfig(BaseModel):
    raw: str
    staging: str
    marts: str
    serving: str
    sim_hidden: str


class GeneratorYamlConfig(BaseModel):
    start_date: date
    end_date: date
    scales: dict[str, int]
    target_churn_rate_min: float
    target_churn_rate_max: float
    missing_industry_rate: float


class FeatureYamlConfig(BaseModel):
    snapshot_start: date
    snapshot_end: date
    horizon_days: int
    min_history_days_for_usage_ratio: int


class SplitWindow(BaseModel):
    start: date
    end: date


class DecisionYamlConfig(BaseModel):
    save_rate_assumption: float
    save_rate_is_assumption: bool
    action_cost_inr: float
    monthly_capacity: int
    currency: str


class ModelingYamlConfig(BaseModel):
    min_pr_auc_gain: float = 0.01
    max_brier_degradation: float = 0.0
    top_k: int = 100


class ExperimentYamlConfig(BaseModel):
    baseline_churn_rate: float
    target_churn_rate: float
    alpha: float
    power: float
    offer_name: str


class AppConfig(BaseModel):
    project_name: str
    version: str
    random_seed: int
    data_is_synthetic: bool
    schemas: SchemaConfig
    generator: GeneratorYamlConfig
    features: FeatureYamlConfig
    splits: dict[str, SplitWindow]
    decision: DecisionYamlConfig
    modeling: ModelingYamlConfig
    experiment: ExperimentYamlConfig


def load_app_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate non-secret YAML configuration."""
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AppConfig(
        project_name=raw["project"]["name"],
        version=str(raw["project"]["version"]),
        random_seed=int(raw["project"]["random_seed"]),
        data_is_synthetic=bool(raw["project"]["data_is_synthetic"]),
        schemas=SchemaConfig(**raw["database"]["schemas"]),
        generator=GeneratorYamlConfig(**raw["generator"]),
        features=FeatureYamlConfig(**raw["features"]),
        splits={k: SplitWindow(**v) for k, v in raw["splits"].items()},
        decision=DecisionYamlConfig(**raw["decision"]),
        modeling=ModelingYamlConfig(**raw.get("modeling", {})),
        experiment=ExperimentYamlConfig(**raw["experiment"]),
    )


@lru_cache(maxsize=1)
def get_env_settings() -> EnvSettings:
    return EnvSettings()


@lru_cache(maxsize=1)
def get_app_config() -> AppConfig:
    return load_app_config(get_env_settings().config_path)
