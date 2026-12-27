"""Fast transactional PostgreSQL COPY bulk loader for raw.* and sim_hidden.*."""

from __future__ import annotations

import io
import logging

import pandas as pd
from sqlalchemy import Engine, text

from data_generator.generator import GeneratedDataset

logger = logging.getLogger(__name__)

# Load strictly in FK dependency order.
RAW_TABLE_LOAD_ORDER: tuple[tuple[str, str], ...] = (
    ("raw.accounts", "accounts"),
    ("raw.users", "users"),
    ("raw.subscriptions", "subscriptions"),
    ("raw.billing", "billing"),
    ("raw.usage_weekly", "usage_weekly"),
    ("raw.support_tickets", "support_tickets"),
)


def _copy_dataframe(raw_conn, table_name: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False, na_rep="")
    buffer.seek(0)
    cols = ", ".join(df.columns)
    sql = f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT CSV, NULL '')"
    with raw_conn.cursor() as cur:
        cur.copy_expert(sql, buffer)


def load_dataset(
    engine: Engine,
    dataset: GeneratedDataset,
    *,
    replace: bool = False,
) -> dict[str, int]:
    """Load generated tables into raw.* and sim_hidden.* in a single transaction."""
    loaded_counts: dict[str, int] = {}

    with engine.begin() as conn:
        if replace:
            logger.info("Truncating raw.* and sim_hidden.account_latent_factors...")
            conn.execute(
                text(
                    "TRUNCATE TABLE raw.usage_weekly, raw.billing, raw.support_tickets, "
                    "raw.subscriptions, raw.users, raw.accounts, "
                    "sim_hidden.account_latent_factors CASCADE;"
                )
            )

        raw_conn = conn.connection
        for table_name, attr in RAW_TABLE_LOAD_ORDER:
            df = getattr(dataset, attr)
            logger.info("Loading %d rows into %s", len(df), table_name)
            _copy_dataframe(raw_conn, table_name, df)
            loaded_counts[table_name] = len(df)

        logger.info(
            "Loading %d rows into sim_hidden.account_latent_factors",
            len(dataset.latent_factors),
        )
        _copy_dataframe(
            raw_conn,
            "sim_hidden.account_latent_factors",
            dataset.latent_factors,
        )
        loaded_counts["sim_hidden.account_latent_factors"] = len(dataset.latent_factors)

    return loaded_counts
