"""Static separation guards enforcing the PDF's no-hidden-variables principle.

Runs anywhere without a PostgreSQL connection.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from churn.settings import PROJECT_ROOT

FORBIDDEN_TERMS = (
    "sim_hidden",
    "latent_risk",
    "segment_archetype",
    "true_cate_churn_delta",
)

# Files explicitly allowed to mention schema/column names (config declarations,
# forbidden-column blocklists, Phase 2 ground-truth writer, or Phase 2 audit evaluation).
EXEMPT_RELATIVE_PATHS = {
    Path("src/churn/settings.py"),
    Path("src/churn/features.py"),
    Path("src/churn/experiment.py"),
    Path("src/churn/uplift.py"),
}


def _scan_files(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    if not root.exists():
        return files
    for pat in patterns:
        files.extend(p for p in root.rglob(pat) if p.is_file())
    return sorted(set(files))


def _strip_sql_comments(sql: str) -> str:
    """Remove -- line comments and /* ... */ block comments before static identifier checks."""
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", "", sql)
    return sql


@pytest.mark.leakage
def test_dbt_models_never_reference_hidden_vars() -> None:
    dbt_models = _scan_files(PROJECT_ROOT / "dbt" / "models", ("*.sql", "*.yml"))
    assert dbt_models, "Expected dbt SQL/YML model files to exist."
    violations: list[str] = []
    for path in dbt_models:
        text = path.read_text(encoding="utf-8")
        cleaned = _strip_sql_comments(text) if path.suffix == ".sql" else text
        for term in FORBIDDEN_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", cleaned):
                violations.append(f"{path.relative_to(PROJECT_ROOT)} mentions '{term}'")
    assert not violations, "Hidden variable leakage in dbt models:\n" + "\n".join(violations)


def _strip_python_docstrings_and_comments(source: str) -> str:
    """Remove Python docstrings and # comments before checking for hidden-table references."""
    import io
    import tokenize

    # Drop triple-quoted docstrings & hash comments simply via regex after comment pass.
    tokens = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                continue
            tokens.append(tok.string)
        text = " ".join(tokens)
    except tokenize.TokenError:
        text = source
    return re.sub(r'"""[\s\S]*?"""', "", text)


@pytest.mark.leakage
def test_api_and_phase1_src_never_reference_hidden_vars() -> None:
    targets = _scan_files(PROJECT_ROOT / "api", ("*.py",)) + _scan_files(
        PROJECT_ROOT / "src" / "churn", ("*.py",)
    )
    violations: list[str] = []
    for path in targets:
        rel = path.relative_to(PROJECT_ROOT)
        if rel in EXEMPT_RELATIVE_PATHS:
            continue
        cleaned = _strip_python_docstrings_and_comments(path.read_text(encoding="utf-8"))
        for term in FORBIDDEN_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", cleaned):
                violations.append(f"{rel} mentions '{term}'")
    assert not violations, "Hidden variable leakage in src/api:\n" + "\n".join(violations)


@pytest.mark.leakage
def test_feature_mart_does_not_expose_cancelled_at_column() -> None:
    sql_path = PROJECT_ROOT / "dbt" / "models" / "marts" / "fct_account_monthly_features.sql"
    text = sql_path.read_text(encoding="utf-8")
    # Extract the outer final SELECT statement starting at line-level `SELECT`.
    final_select = text.rsplit("\nSELECT\n", maxsplit=1)[-1]
    assert "AS cancelled_at" not in final_select
    assert "AS end_date" not in final_select
    assert "is_usage_history_complete" in final_select
