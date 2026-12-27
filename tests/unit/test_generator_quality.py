"""Pure-Python quality, invariant, determinism, and separation tests for M1 generator."""

from __future__ import annotations

import pytest

from data_generator.config import GeneratorConfig
from data_generator.generator import compute_diagnostics, generate_dataset


@pytest.fixture(scope="module")
def thin_dataset_seed42():
    cfg = GeneratorConfig.from_app_config(scale="thin", seed=42)
    return generate_dataset(cfg), cfg


@pytest.mark.unit
def test_generator_is_deterministic() -> None:
    cfg = GeneratorConfig.from_app_config(scale="thin", seed=42)
    d1 = compute_diagnostics(generate_dataset(cfg))
    d2 = compute_diagnostics(generate_dataset(cfg))
    assert d1["content_sha256"] == d2["content_sha256"]
    assert d1["row_counts"] == d2["row_counts"]

    cfg_other = GeneratorConfig.from_app_config(scale="thin", seed=99)
    d3 = compute_diagnostics(generate_dataset(cfg_other))
    assert d3["content_sha256"] != d1["content_sha256"]


@pytest.mark.unit
def test_churn_rate_and_invariants(thin_dataset_seed42) -> None:
    dataset, cfg = thin_dataset_seed42
    diag = compute_diagnostics(dataset)

    churn_rate = diag["churn_rate_90d"]
    assert cfg.target_churn_rate_min <= churn_rate <= cfg.target_churn_rate_max, (
        f"90-day churn rate {churn_rate:.4f} outside target "
        f"[{cfg.target_churn_rate_min}, {cfg.target_churn_rate_max}]"
    )
    assert diag["post_cancel_usage_violations"] == 0
    assert diag["post_cancel_invoice_violations"] == 0
    assert diag["post_cancel_ticket_violations"] == 0
    assert diag["non_monday_week_violations"] == 0
    assert 0.01 <= diag["missing_industry_rate"] <= 0.15


@pytest.mark.unit
def test_foreign_keys_and_value_constraints(thin_dataset_seed42) -> None:
    dataset, _ = thin_dataset_seed42
    valid_accounts = set(dataset.accounts["account_id"])
    valid_users = set(dataset.users["user_id"])

    assert dataset.accounts["account_id"].is_unique
    assert dataset.users["user_id"].is_unique
    assert dataset.subscriptions["subscription_id"].is_unique
    assert dataset.billing["invoice_id"].is_unique
    assert dataset.support_tickets["ticket_id"].is_unique

    assert set(dataset.users["account_id"]).issubset(valid_accounts)
    assert set(dataset.subscriptions["account_id"]).issubset(valid_accounts)
    assert set(dataset.billing["account_id"]).issubset(valid_accounts)
    assert set(dataset.support_tickets["account_id"]).issubset(valid_accounts)
    assert set(dataset.usage_weekly["user_id"]).issubset(valid_users)

    assert (dataset.billing["amount"] >= 0).all()
    assert (dataset.subscriptions["mrr"] >= 0).all()
    assert (dataset.subscriptions["seats"] > 0).all()
    assert (dataset.usage_weekly["events"] >= 0).all()

    resolved = dataset.support_tickets.dropna(subset=["resolved_at"])
    assert (resolved["resolved_at"] >= resolved["opened_at"]).all()

    ended = dataset.subscriptions.dropna(subset=["end_date"])
    assert (ended["end_date"] >= ended["start_date"]).all()


@pytest.mark.unit
def test_no_overlapping_active_subscriptions(thin_dataset_seed42) -> None:
    dataset, _ = thin_dataset_seed42
    for _, grp in dataset.subscriptions.groupby("account_id"):
        if len(grp) <= 1:
            continue
        ordered = grp.sort_values("start_date").reset_index(drop=True)
        for i in range(len(ordered) - 1):
            curr_end = ordered.loc[i, "end_date"]
            next_start = ordered.loc[i + 1, "start_date"]
            assert curr_end is not None and curr_end <= next_start


@pytest.mark.unit
def test_raw_tables_exclude_hidden_variables(thin_dataset_seed42) -> None:
    dataset, _ = thin_dataset_seed42
    forbidden = {"latent_risk", "segment_archetype", "true_cate_churn_delta"}
    for table in (
        dataset.accounts,
        dataset.users,
        dataset.subscriptions,
        dataset.billing,
        dataset.usage_weekly,
        dataset.support_tickets,
    ):
        assert forbidden.isdisjoint(set(table.columns))
