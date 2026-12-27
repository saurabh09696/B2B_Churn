"""Domain distributions and constants for realistic B2B SaaS synthetic data."""

from __future__ import annotations

from dataclasses import dataclass

INDUSTRIES: tuple[str, ...] = (
    "fintech",
    "healthcare",
    "ecommerce",
    "logistics",
    "edtech",
    "devtools",
    "manufacturing",
    "hr_tech",
)

COMPANY_SIZES: tuple[str, ...] = ("startup", "smb", "mid_market", "enterprise")
COMPANY_SIZE_PROBS: tuple[float, ...] = (0.30, 0.35, 0.25, 0.10)

PLANS: tuple[str, ...] = ("starter", "growth", "pro", "enterprise")
PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")
PRIORITY_PROBS: tuple[float, ...] = (0.40, 0.35, 0.18, 0.07)

SEGMENT_ARCHETYPES: tuple[str, ...] = ("champion", "steady", "volatile", "at_risk")
SEGMENT_PROBS: tuple[float, ...] = (0.28, 0.42, 0.18, 0.12)


@dataclass(frozen=True)
class SizeProfile:
    seat_min: int
    seat_max: int
    # Monthly revenue per seat in INR (aligns with PDF ₹20L ARR / ₹10k action cost examples).
    mrr_per_seat_min: float
    mrr_per_seat_max: float
    plan_probs: tuple[float, ...]
    renewal_cycle_months: tuple[int, ...]
    base_weekly_events: float
    base_ticket_rate_per_month: float


SIZE_PROFILES: dict[str, SizeProfile] = {
    "startup": SizeProfile(
        seat_min=3,
        seat_max=10,
        mrr_per_seat_min=2200.0,
        mrr_per_seat_max=4000.0,
        plan_probs=(0.60, 0.30, 0.09, 0.01),
        renewal_cycle_months=(1, 1, 3, 12),
        base_weekly_events=18.0,
        base_ticket_rate_per_month=0.35,
    ),
    "smb": SizeProfile(
        seat_min=8,
        seat_max=25,
        mrr_per_seat_min=3000.0,
        mrr_per_seat_max=5500.0,
        plan_probs=(0.25, 0.50, 0.22, 0.03),
        renewal_cycle_months=(3, 6, 12, 12),
        base_weekly_events=22.0,
        base_ticket_rate_per_month=0.55,
    ),
    "mid_market": SizeProfile(
        seat_min=20,
        seat_max=60,
        mrr_per_seat_min=3800.0,
        mrr_per_seat_max=6800.0,
        plan_probs=(0.05, 0.25, 0.50, 0.20),
        renewal_cycle_months=(6, 12, 12),
        base_weekly_events=26.0,
        base_ticket_rate_per_month=0.90,
    ),
    "enterprise": SizeProfile(
        seat_min=45,
        seat_max=120,
        mrr_per_seat_min=4500.0,
        mrr_per_seat_max=8500.0,
        plan_probs=(0.00, 0.05, 0.30, 0.65),
        renewal_cycle_months=(12,),
        base_weekly_events=30.0,
        base_ticket_rate_per_month=1.35,
    ),
}

# Monthly churn log-odds weights.
# Calibrated so ~5-10% of active account-month snapshots churn within the next 90 days.
CHURN_LOGIT_PARAMS: dict[str, float] = {
    "intercept": -5.75,
    "low_seat_util": 1.35,       # (1 - seat_utilization)
    "falling_usage": 1.05,       # max(0, 1 - usage_ratio)
    "late_invoice_ratio": 1.15,  # fraction of recent invoices late/unpaid
    "open_ticket_pressure": 0.48,  # log1p(open_or_urgent_tickets)
    "near_renewal": 0.72,        # 1 if within 45 days of scheduled renewal
    "latent_risk": 0.78,         # unobserved hidden factor (stored ONLY in sim_hidden)
    "noise_std": 0.45,           # irreducible random shock
}
