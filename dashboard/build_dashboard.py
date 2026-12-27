"""Builds a self-contained 4-page HTML BI dashboard from serving.v_latest_account_scores.

Matches dashboard/POWER_BI_SPEC.md (Portfolio Overview, Ranked Account List,
Model Score Drivers, and ROI Simulator with What-If sliders + Top-100 warning banner).
Power BI Desktop (.pbix) remains documented in POWER_BI_SPEC.md as a proprietary GUI deliverable.

Usage:
    python dashboard/build_dashboard.py
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import text

from churn.db import create_db_engine
from churn.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)
TEMPLATE_HTML = PROJECT_ROOT / "dashboard" / "template.html"
OUT_HTML = PROJECT_ROOT / "dashboard" / "dashboard.html"
PLACEHOLDER = "__PAYLOAD_JSON__"

# Canonical query aligned with api/repository.py and dashboard/POWER_BI_SPEC.md.
DASHBOARD_SQL = text(
    """
    SELECT
        s.account_id,
        s.snapshot_date::text AS snapshot_date,
        s.churn_probability::float AS churn_probability,
        s.risk_tier,
        s.arr::float AS arr,
        s.expected_value::float AS expected_value,
        s.top_drivers,
        s.model_version,
        s.scored_at::text AS scored_at,
        COALESCE(d.industry, 'unknown') AS industry,
        COALESCE(d.company_size, 'unknown') AS company_size,
        COALESCE(d.current_plan, 'unknown') AS current_plan,
        COALESCE(d.current_seats, 0)::int AS current_seats
    FROM serving.v_latest_account_scores AS s
    LEFT JOIN marts.dim_accounts AS d
        USING (account_id)
    ORDER BY s.expected_value DESC, s.churn_probability DESC, s.account_id ASC
    """
)


def fetch_dashboard_rows() -> list[dict[str, Any]]:
    engine = create_db_engine()
    with engine.connect() as conn:
        rows = conn.execute(DASHBOARD_SQL).mappings().all()
    return [dict(r) for r in rows]


def render_dashboard_html(rows: list[dict[str, Any]]) -> str:
    template = TEMPLATE_HTML.read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise ValueError(f"Placeholder '{PLACEHOLDER}' missing from {TEMPLATE_HTML}")
    payload_json = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(PLACEHOLDER, payload_json, 1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    rows = fetch_dashboard_rows()
    if not rows:
        raise RuntimeError("serving.v_latest_account_scores is empty. Run churn.score first.")
    html = render_dashboard_html(rows)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    logger.info("Wrote %s (%d rows, %d bytes)", OUT_HTML, len(rows), len(html.encode("utf-8")))


if __name__ == "__main__":
    main()
