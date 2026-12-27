"""FastAPI delivery service for B2B Churn & Retention Analytics.

Endpoints (project spec v1.0, p. 7):
    GET /health
    GET /accounts/at-risk?limit=50
    GET /accounts/{account_id}/risk
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Query

from api.repository import PostgresScoreRepository, ScoreRepository
from api.schemas import AccountRiskResponse, AtRiskListResponse, HealthResponse
from churn.db import create_db_engine
from churn.settings import get_app_config

app = FastAPI(
    title="B2B Churn & Retention Analytics API",
    version="0.1.0",
    description=(
        "Serves calibrated 90-day churn probabilities, non-causal model score drivers, "
        "and expected-value rankings from `serving.v_latest_account_scores` "
        "(same source of truth read by Power BI)."
    ),
)


@lru_cache(maxsize=1)
def _default_repository() -> PostgresScoreRepository:
    return PostgresScoreRepository(create_db_engine())


def get_repository() -> ScoreRepository:
    return _default_repository()


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(repo: ScoreRepository = Depends(get_repository)) -> HealthResponse:
    info = repo.get_health()
    return HealthResponse(**info)


# NOTE: Define static `/accounts/at-risk` BEFORE `/accounts/{account_id}/risk`
# so FastAPI matches it cleanly.
@app.get("/accounts/at-risk", response_model=AtRiskListResponse, tags=["accounts"])
def list_at_risk_accounts(
    limit: int = Query(default=50, ge=1, le=500, description="Max accounts to return"),
    repo: ScoreRepository = Depends(get_repository),
) -> AtRiskListResponse:
    cfg = get_app_config()
    rows = repo.get_at_risk_accounts(limit=limit)
    accounts = [AccountRiskResponse(**row) for row in rows]
    snap = accounts[0].snapshot_date if accounts else None
    ver = accounts[0].model_version if accounts else None
    return AtRiskListResponse(
        snapshot_date=snap,
        model_version=ver,
        save_rate_is_assumption=cfg.decision.save_rate_is_assumption,
        count=len(accounts),
        accounts=accounts,
    )


@app.get(
    "/accounts/{account_id}/risk",
    response_model=AccountRiskResponse,
    tags=["accounts"],
    responses={404: {"description": "Account not found in latest scored snapshot"}},
)
def get_account_risk(
    account_id: str,
    repo: ScoreRepository = Depends(get_repository),
) -> AccountRiskResponse:
    row = repo.get_account_risk(account_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Account '{account_id}' not found in latest scored snapshot.",
        )
    return AccountRiskResponse(**row)
