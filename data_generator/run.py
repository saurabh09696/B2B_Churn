"""CLI entrypoint for generating and loading synthetic B2B SaaS data.

Examples:
    python -m data_generator.run --scale thin --seed 42 --dry-run
    python -m data_generator.run --scale thin --seed 42 --init-db --replace
    python -m data_generator.run --scale full --seed 42 --replace
"""

from __future__ import annotations

import argparse
import json
import logging

from churn.db import apply_sql_directory, create_db_engine
from data_generator.config import GeneratorConfig
from data_generator.generator import compute_diagnostics, generate_dataset
from data_generator.loader import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic B2B SaaS data generator")
    parser.add_argument(
        "--scale",
        choices=("thin", "full"),
        default="thin",
        help="Dataset size preset from configs/base.yaml (default: thin=500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed override (defaults to project.random_seed in configs/base.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and print diagnostics without connecting to PostgreSQL",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Apply idempotent SQL DDL scripts in sql/ before loading",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Truncate existing raw & sim_hidden.account_latent_factors rows before load",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    cfg = GeneratorConfig.from_app_config(scale=args.scale, seed=args.seed)

    logging.info(
        "Generating scale=%s (n_accounts=%d, seed=%d)...",
        args.scale,
        cfg.n_accounts,
        cfg.seed,
    )
    dataset = generate_dataset(cfg)
    diagnostics = compute_diagnostics(dataset)
    print(json.dumps(diagnostics, indent=2))

    if args.dry_run:
        logging.info("Dry run complete — skipped database load.")
        return

    engine = create_db_engine()
    if args.init_db:
        applied = apply_sql_directory(engine)
        logging.info("Applied DDL scripts: %s", applied)

    counts = load_dataset(engine, dataset, replace=args.replace)
    logging.info("Loaded tables: %s", counts)


if __name__ == "__main__":
    main()
