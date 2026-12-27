"""Unit tests for centralized YAML configuration and secret handling."""

from __future__ import annotations

import pytest

from churn.settings import EnvSettings, load_app_config


@pytest.mark.unit
def test_load_app_config_values() -> None:
    cfg = load_app_config()
    assert cfg.project_name == "b2b-churn"
    assert cfg.random_seed == 42
    assert cfg.data_is_synthetic is True
    assert cfg.generator.scales["thin"] == 500
    assert cfg.generator.scales["full"] == 5000
    assert cfg.features.horizon_days == 90
    assert cfg.decision.save_rate_is_assumption is True
    assert cfg.schemas.sim_hidden == "sim_hidden"


@pytest.mark.unit
def test_env_settings_masks_password_in_repr() -> None:
    env = EnvSettings(DB_PASSWORD="super-secret-value")  # type: ignore[call-arg]
    assert "super-secret-value" not in repr(env)
    assert "super-secret-value" not in str(env)
    assert "super-secret-value" in env.build_sqlalchemy_url()
