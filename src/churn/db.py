"""SQLAlchemy 2.x database engine factory and DDL helpers."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import Engine, create_engine, text

from churn.settings import PROJECT_ROOT, EnvSettings, get_env_settings

logger = logging.getLogger(__name__)


def create_db_engine(env: EnvSettings | None = None) -> Engine:
    """Create a pooled SQLAlchemy engine using credentials from EnvSettings."""
    settings = env or get_env_settings()
    if not settings.db_password.get_secret_value():
        raise ValueError(
            "DB_PASSWORD is empty. Copy .env.example to .env and set your PostgreSQL password."
        )
    return create_engine(
        settings.build_sqlalchemy_url(),
        pool_pre_ping=True,
        future=True,
    )


def check_connection(engine: Engine) -> str:
    """Verify database connectivity and return PostgreSQL server version string."""
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version();")).scalar_one()
    return str(version)


def apply_sql_directory(engine: Engine, sql_dir: Path | None = None) -> list[str]:
    """Execute idempotent SQL files in lexical order within a transaction."""
    target_dir = sql_dir or (PROJECT_ROOT / "sql")
    sql_files = sorted(target_dir.glob("*.sql"))
    applied: list[str] = []

    with engine.begin() as conn:
        for sql_file in sql_files:
            logger.info("Applying SQL script: %s", sql_file.name)
            conn.execute(text(sql_file.read_text(encoding="utf-8")))
            applied.append(sql_file.name)

    return applied
