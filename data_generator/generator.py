"""Deterministic longitudinal synthetic B2B SaaS data generator.

Produces 6 operational tables (raw.*) and 1 strictly isolated hidden-factor table
(sim_hidden.account_latent_factors). All IDs are deterministic for exact seed reproducibility.
"""

from __future__ import annotations

import calendar
import hashlib
import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from data_generator.config import GeneratorConfig
from data_generator.defects import inject_late_ticket_closures, inject_missing_industry
from data_generator.distributions import (
    CHURN_LOGIT_PARAMS,
    COMPANY_SIZE_PROBS,
    COMPANY_SIZES,
    INDUSTRIES,
    PLANS,
    PRIORITIES,
    PRIORITY_PROBS,
    SEGMENT_ARCHETYPES,
    SEGMENT_PROBS,
    SIZE_PROFILES,
)


@dataclass
class GeneratedDataset:
    accounts: pd.DataFrame
    users: pd.DataFrame
    subscriptions: pd.DataFrame
    billing: pd.DataFrame
    usage_weekly: pd.DataFrame
    support_tickets: pd.DataFrame
    latent_factors: pd.DataFrame  # Strictly for sim_hidden.* ONLY


def _add_months(d: date, months: int) -> date:
    total = (d.month - 1) + months
    year = d.year + total // 12
    month = total % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _iter_months(start: date, end: date) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _mondays_in_range(start: date, end: date) -> list[date]:
    days_to_monday = (7 - start.weekday()) % 7
    cur = start if start.weekday() == 0 else start + timedelta(days=days_to_monday)
    out: list[date] = []
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=7)
    return out


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def generate_dataset(config: GeneratorConfig) -> GeneratedDataset:
    """Generate a reproducible synthetic B2B SaaS dataset."""
    rng = np.random.default_rng(config.seed)
    months = _iter_months(config.start_date, config.end_date)
    all_mondays = _mondays_in_range(config.start_date, config.end_date)
    mondays_by_ym: dict[tuple[int, int], list[date]] = {}
    for mon in all_mondays:
        mondays_by_ym.setdefault((mon.year, mon.month), []).append(mon)

    # Pre-split signup cohorts: ~45% pre-2024 mature accounts so early 2024 snapshots have history.
    pre_span_days = (date(2023, 12, 31) - config.earliest_signup_date).days
    in_span_days = (config.latest_signup_date - date(2024, 1, 1)).days

    accounts_rows: list[dict] = []
    users_rows: list[dict] = []
    sub_rows: list[dict] = []
    billing_rows: list[dict] = []
    usage_rows: list[dict] = []
    ticket_rows: list[dict] = []
    latent_rows: list[dict] = []

    user_counter = 0
    sub_counter = 0
    inv_counter = 0
    tkt_counter = 0

    archetype_base_health = {
        "champion": 0.88,
        "steady": 0.72,
        "volatile": 0.56,
        "at_risk": 0.36,
    }
    archetype_latent_mean = {
        "champion": -0.65,
        "steady": -0.05,
        "volatile": 0.35,
        "at_risk": 0.90,
    }

    for i in range(1, config.n_accounts + 1):
        account_id = f"ACC-{i:05d}"
        industry = str(rng.choice(INDUSTRIES))
        company_size = str(rng.choice(COMPANY_SIZES, p=COMPANY_SIZE_PROBS))
        profile = SIZE_PROFILES[company_size]
        archetype = str(rng.choice(SEGMENT_ARCHETYPES, p=SEGMENT_PROBS))

        if rng.random() < 0.45:
            signup_date = config.earliest_signup_date + timedelta(
                days=int(rng.integers(0, pre_span_days + 1))
            )
        else:
            signup_date = date(2024, 1, 1) + timedelta(
                days=int(rng.integers(0, in_span_days + 1))
            )

        latent_risk = float(
            np.clip(rng.normal(archetype_latent_mean[archetype], 0.55), -2.5, 2.5)
        )

        accounts_rows.append(
            {
                "account_id": account_id,
                "industry": industry,
                "company_size": company_size,
                "signup_date": signup_date,
            }
        )
        latent_rows.append(
            {
                "account_id": account_id,
                "latent_risk": round(latent_risk, 6),
                "segment_archetype": archetype,
                "seed": config.seed,
            }
        )

        seats = int(rng.integers(profile.seat_min, profile.seat_max + 1))
        plan = str(rng.choice(PLANS, p=profile.plan_probs))
        mrr_per_seat = float(rng.uniform(profile.mrr_per_seat_min, profile.mrr_per_seat_max))
        mrr = round(seats * mrr_per_seat, 2)
        cycle_months = int(rng.choice(profile.renewal_cycle_months))

        # Align initial subscription period end (`renewal_date`) to the first scheduled
        # renewal strictly after start_date. Every renewal or plan change emits a NEW
        # immutable subscription row — NEVER mutating `renewal_date` on past periods!
        renewal_date = _add_months(signup_date, cycle_months)
        while renewal_date < config.start_date:
            renewal_date = _add_months(renewal_date, cycle_months)
        # Ensure `sub_start` <= `renewal_date` and period length <= cycle_months
        # (prevents artificial >366-day days_to_renewal artifacts).
        if (renewal_date - signup_date).days > cycle_months * 31:
            sub_start = _add_months(renewal_date, -cycle_months)
            if sub_start < signup_date:
                sub_start = signup_date
        else:
            sub_start = signup_date

        # Create seat users.
        user_ids: list[str] = []
        n_users = seats
        for _ in range(n_users):
            user_counter += 1
            uid = f"USR-{user_counter:06d}"
            created_offset = int(rng.integers(0, 15))
            u_created = min(signup_date + timedelta(days=created_offset), config.end_date)
            user_ids.append(uid)
            users_rows.append(
                {
                    "user_id": uid,
                    "account_id": account_id,
                    "created_at": u_created,
                    "deactivated_at": None,
                }
            )

        # Optional mid-lifecycle plan change (exercises end_date vs cancelled_at distinction).
        will_change_plan = rng.random() < config.plan_change_rate
        plan_change_ym: tuple[int, int] | None = None
        if will_change_plan:
            eligible = [
                ym
                for ym in months
                if _month_end(ym[0], ym[1]) > signup_date + timedelta(days=60)
                and _month_end(ym[0], ym[1]) < config.end_date - timedelta(days=60)
            ]
            if eligible:
                idx = int(rng.integers(0, len(eligible)))
                plan_change_ym = eligible[idx]

        # Simulate account month-by-month with IMMUTABLE subscription period rows.
        health = float(np.clip(archetype_base_health[archetype] + rng.normal(0, 0.08), 0.12, 0.98))
        prev_usage_mult = health
        cancelled_at: date | None = None
        open_ticket_count = 0
        recent_late_ratio = 0.0
        account_user_start_idx = len(users_rows) - n_users

        for y, m in months:
            m_start = date(y, m, 1)
            m_end = _month_end(y, m)
            if m_end < signup_date:
                continue

            # Close current immutable period and open a fresh row whenever renewal rolls past
            # m_start (NEVER overwrite renewal_date on an existing row!).
            while renewal_date < m_start:
                period_end = max(renewal_date, sub_start)
                if period_end > sub_start:
                    sub_counter += 1
                    sub_rows.append(
                        {
                            "subscription_id": f"SUB-{sub_counter:06d}",
                            "account_id": account_id,
                            "plan": plan,
                            "seats": seats,
                            "mrr": mrr,
                            "start_date": sub_start,
                            "end_date": period_end,
                            "renewal_date": period_end,
                            "cancelled_at": None,
                        }
                    )
                    sub_start = period_end
                renewal_date = _add_months(renewal_date, cycle_months)

            # Mid-lifecycle plan upgrade/downgrade on the 1st of plan_change_ym.
            if plan_change_ym == (y, m) and m_start > sub_start:
                sub_counter += 1
                sub_rows.append(
                    {
                        "subscription_id": f"SUB-{sub_counter:06d}",
                        "account_id": account_id,
                        "plan": plan,
                        "seats": seats,
                        "mrr": mrr,
                        "start_date": sub_start,
                        "end_date": m_start,
                        "renewal_date": renewal_date,
                        "cancelled_at": None,
                    }
                )
                sub_start = m_start
                plan_step = int(rng.choice([-1, 1]))
                new_plan_idx = min(len(PLANS) - 1, max(0, PLANS.index(plan) + plan_step))
                plan = PLANS[new_plan_idx]
                mrr = round(mrr * float(rng.uniform(0.85, 1.28)), 2)

            # Evolve latent behavioral health with drift and occasional shocks.
            if archetype == "at_risk":
                drift = -0.025
            elif archetype == "volatile":
                drift = -0.01
            else:
                drift = 0.002
            shock = float(rng.normal(0, 0.085))
            if rng.random() < 0.055:
                shock -= float(rng.uniform(0.15, 0.35))
            health = float(np.clip(health + drift + shock, 0.06, 0.99))

            # Behavioral observables tied to health.
            seat_util = float(np.clip(health * rng.uniform(0.75, 1.08), 0.05, 1.0))
            usage_mult = float(np.clip(health * rng.uniform(0.72, 1.15), 0.05, 1.35))
            usage_ratio_approx = usage_mult / max(prev_usage_mult, 0.15)
            falling_usage = max(0.0, 1.0 - usage_ratio_approx)
            prev_usage_mult = 0.65 * prev_usage_mult + 0.35 * usage_mult

            # Billing invoice timeliness.
            due_day = min(15, m_end.day)
            due_date = max(signup_date, date(y, m, due_day))
            late_prob = float(np.clip(0.04 + 0.42 * (1.0 - health), 0.02, 0.72))
            is_late = rng.random() < late_prob
            recent_late_ratio = 0.55 * recent_late_ratio + 0.45 * float(is_late)

            # Support ticket pressure.
            tkt_rate = profile.base_ticket_rate_per_month * (1.0 + 1.8 * (1.0 - health))
            n_tickets = int(rng.poisson(tkt_rate))

            # Renewal proximity.
            days_to_renewal = (renewal_date - m_end).days
            near_renewal = 1.0 if 0 <= days_to_renewal <= 45 else 0.0

            # Monthly churn hazard (strictly tied to drivers + hidden factor + noise).
            ticket_pressure = math.log1p(open_ticket_count + n_tickets)
            logit = (
                CHURN_LOGIT_PARAMS["intercept"]
                + CHURN_LOGIT_PARAMS["low_seat_util"] * (1.0 - seat_util)
                + CHURN_LOGIT_PARAMS["falling_usage"] * falling_usage
                + CHURN_LOGIT_PARAMS["late_invoice_ratio"] * recent_late_ratio
                + CHURN_LOGIT_PARAMS["open_ticket_pressure"] * ticket_pressure
                + CHURN_LOGIT_PARAMS["near_renewal"] * near_renewal
                + CHURN_LOGIT_PARAMS["latent_risk"] * latent_risk
                + float(rng.normal(0.0, CHURN_LOGIT_PARAMS["noise_std"]))
            )
            p_churn = _sigmoid(logit)

            # Only allow churn strictly after account signup + 30 days.
            can_churn = m_end > signup_date + timedelta(days=30)
            if can_churn and rng.random() < p_churn:
                min_day = (signup_date - m_start).days + 1 if signup_date >= m_start else 1
                cancel_day = int(rng.integers(max(1, min_day), m_end.day + 1))
                cancelled_at = date(y, m, min(cancel_day, m_end.day))

            active_cutoff = cancelled_at if cancelled_at is not None else m_end

            # Generate billing row only if due_date <= active_cutoff.
            if due_date <= active_cutoff:
                inv_counter += 1
                if not is_late:
                    early_days = int(rng.integers(0, 6))
                    paid_date: date | None = max(due_date - timedelta(days=early_days), signup_date)
                elif rng.random() < 0.25:
                    paid_date = None  # Still unpaid
                else:
                    delay = int(rng.integers(3, 38))
                    candidate = due_date + timedelta(days=delay)
                    paid_date = candidate if candidate <= config.end_date else None
                billing_rows.append(
                    {
                        "invoice_id": f"INV-{inv_counter:07d}",
                        "account_id": account_id,
                        "due_date": due_date,
                        "paid_date": paid_date,
                        "amount": mrr,
                    }
                )

            # Generate support tickets strictly on or before active_cutoff.
            month_open = 0
            span_days = max(1, (active_cutoff - max(m_start, signup_date)).days + 1)
            for _ in range(n_tickets):
                tkt_counter += 1
                opened = max(m_start, signup_date) + timedelta(days=int(rng.integers(0, span_days)))
                priority = str(rng.choice(PRIORITIES, p=PRIORITY_PROBS))
                base_resolve = int(rng.integers(1, 14)) + (12 if health < 0.4 else 0)
                if rng.random() < 0.14 * (1.2 - health):
                    resolved: date | None = None
                    month_open += 1
                else:
                    res_cand = opened + timedelta(days=base_resolve)
                    resolved = res_cand if res_cand <= config.end_date else None
                    if resolved is None or resolved > m_end:
                        month_open += 1
                ticket_rows.append(
                    {
                        "ticket_id": f"TKT-{tkt_counter:07d}",
                        "account_id": account_id,
                        "opened_at": opened,
                        "resolved_at": resolved,
                        "priority": priority,
                    }
                )
            open_ticket_count = month_open

            # Generate weekly usage rows (Mondays only, strictly <= active_cutoff).
            month_mondays = [
                mon
                for mon in mondays_by_ym.get((y, m), [])
                if mon >= signup_date and mon <= active_cutoff
            ]
            if month_mondays:
                active_k = max(1, round(n_users * seat_util))
                active_subset = set(
                    rng.choice(user_ids, size=min(active_k, n_users), replace=False).tolist()
                )
                base_ev = max(1.0, profile.base_weekly_events * usage_mult)
                for mon in month_mondays:
                    # Only emit rows for active users + small fraction of idle zero rows
                    for uid in user_ids:
                        if uid in active_subset:
                            ev = int(rng.poisson(base_ev))
                            usage_rows.append(
                                {"user_id": uid, "week_start": mon, "events": ev}
                            )
                        elif rng.random() < 0.10:
                            usage_rows.append(
                                {"user_id": uid, "week_start": mon, "events": 0}
                            )

            if cancelled_at is not None:
                # Deactivate seat users upon churn.
                for u_idx in range(account_user_start_idx, account_user_start_idx + n_users):
                    if users_rows[u_idx]["deactivated_at"] is None:
                        users_rows[u_idx]["deactivated_at"] = max(
                            users_rows[u_idx]["created_at"], cancelled_at
                        )
                break

        # Finalize last subscription row for this account.
        sub_counter += 1
        sub_rows.append(
            {
                "subscription_id": f"SUB-{sub_counter:06d}",
                "account_id": account_id,
                "plan": plan,
                "seats": seats,
                "mrr": mrr,
                "start_date": sub_start,
                "end_date": cancelled_at,
                "renewal_date": renewal_date,
                "cancelled_at": cancelled_at,
            }
        )

    accounts_df = pd.DataFrame(accounts_rows)
    users_df = pd.DataFrame(users_rows)
    subs_df = pd.DataFrame(sub_rows)
    billing_df = pd.DataFrame(billing_rows)
    usage_df = pd.DataFrame(usage_rows)
    tickets_df = pd.DataFrame(ticket_rows)
    latent_df = pd.DataFrame(latent_rows)

    # Inject controlled realistic defects (preserving valid FKs & invariants).
    accounts_df = inject_missing_industry(accounts_df, config.missing_industry_rate, rng)
    tickets_df = inject_late_ticket_closures(
        tickets_df,
        config.late_ticket_defect_rate,
        pd.Timestamp(config.end_date),
        rng,
    )

    return GeneratedDataset(
        accounts=accounts_df,
        users=users_df,
        subscriptions=subs_df,
        billing=billing_df,
        usage_weekly=usage_df,
        support_tickets=tickets_df,
        latent_factors=latent_df,
    )


def compute_diagnostics(dataset: GeneratedDataset) -> dict[str, object]:
    """Compute data-quality invariants and exact 90-day snapshot churn rate."""
    subs = dataset.subscriptions.copy()
    cancelled_map = (
        subs.dropna(subset=["cancelled_at"])
        .groupby("account_id")["cancelled_at"]
        .min()
        .to_dict()
    )

    # Check 90-day active account-month churn rate across Mar 2024 - Sep 2025.
    snap_dates = [
        _month_end(y, m) for y, m in _iter_months(date(2024, 3, 1), date(2025, 9, 1))
    ]
    active_rows = 0
    positive_rows = 0
    for s in snap_dates:
        s_end = s + timedelta(days=90)
        mask = (
            (subs["start_date"] <= s)
            & (subs["end_date"].isna() | (subs["end_date"] > s))
            & (subs["cancelled_at"].isna() | (subs["cancelled_at"] > s))
        )
        active_accts = subs.loc[mask, "account_id"].unique()
        active_rows += len(active_accts)
        for aid in active_accts:
            c_dt = cancelled_map.get(aid)
            if c_dt is not None and s < c_dt <= s_end:
                positive_rows += 1

    churn_rate_90d = positive_rows / active_rows if active_rows else 0.0

    # Check post-cancel violations.
    user_acct = dataset.users.set_index("user_id")["account_id"].to_dict()
    post_cancel_usage = 0
    if not dataset.usage_weekly.empty:
        u_accts = dataset.usage_weekly["user_id"].map(user_acct)
        u_canc = u_accts.map(cancelled_map)
        post_cancel_usage = int(
            (u_canc.notna() & (dataset.usage_weekly["week_start"] > u_canc)).sum()
        )

    post_cancel_invoices = 0
    if not dataset.billing.empty:
        b_canc = dataset.billing["account_id"].map(cancelled_map)
        post_cancel_invoices = int(
            (b_canc.notna() & (dataset.billing["due_date"] > b_canc)).sum()
        )

    post_cancel_tickets = 0
    if not dataset.support_tickets.empty:
        t_canc = dataset.support_tickets["account_id"].map(cancelled_map)
        post_cancel_tickets = int(
            (t_canc.notna() & (dataset.support_tickets["opened_at"] > t_canc)).sum()
        )

    non_monday_weeks = (
        0
        if dataset.usage_weekly.empty
        else int(sum(d.weekday() != 0 for d in dataset.usage_weekly["week_start"]))
    )

    missing_industry_rate = float(dataset.accounts["industry"].isna().mean())

    # Deterministic content hash (stable across identical seeds).
    hasher = hashlib.sha256()
    for name in ("accounts", "subscriptions", "billing", "support_tickets", "latent_factors"):
        df = getattr(dataset, name)
        hasher.update(f"{name}:{len(df)}:".encode())
        hasher.update(df.to_csv(index=False).encode("utf-8"))

    return {
        "row_counts": {
            "accounts": len(dataset.accounts),
            "users": len(dataset.users),
            "subscriptions": len(dataset.subscriptions),
            "billing": len(dataset.billing),
            "usage_weekly": len(dataset.usage_weekly),
            "support_tickets": len(dataset.support_tickets),
            "sim_hidden.account_latent_factors": len(dataset.latent_factors),
        },
        "active_account_months": active_rows,
        "churn_positives_90d": positive_rows,
        "churn_rate_90d": round(churn_rate_90d, 4),
        "missing_industry_rate": round(missing_industry_rate, 4),
        "post_cancel_usage_violations": post_cancel_usage,
        "post_cancel_invoice_violations": post_cancel_invoices,
        "post_cancel_ticket_violations": post_cancel_tickets,
        "non_monday_week_violations": non_monday_weeks,
        "unique_cancelled_accounts": len(cancelled_map),
        "content_sha256": hasher.hexdigest()[:16],
    }
