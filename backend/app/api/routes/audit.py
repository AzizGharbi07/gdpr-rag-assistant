from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status

from app.api.dependencies import get_audit_repository
from app.schemas.pii import (
    PiiAuditLogItem,
    PiiAuditSummaryResponse,
    QueryTraceItem,
    QueryTraceListResponse,
)
from app.services.audit import AuditRepository

router = APIRouter(prefix="/api/v1/audit", tags=["audit"])


@router.get("/pii", response_model=PiiAuditSummaryResponse, status_code=status.HTTP_200_OK)
def get_pii_audit_logs(
    repo: Annotated[AuditRepository, Depends(get_audit_repository)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PiiAuditSummaryResponse:
    """Return recent PII redaction audit records (counts only) and aggregated totals."""
    items, totals = repo.list_pii_audit_logs(limit=limit)
    return PiiAuditSummaryResponse(
        items=[PiiAuditLogItem.model_validate(item) for item in items],
        totals_by_entity_type=totals,
    )


@router.get("/traces", response_model=QueryTraceListResponse, status_code=status.HTTP_200_OK)
def get_query_traces(
    repo: Annotated[AuditRepository, Depends(get_audit_repository)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> QueryTraceListResponse:
    """Return recent RAG query observability traces (latency, tokens, cost)."""
    items = repo.list_query_traces(limit=limit)
    return QueryTraceListResponse(items=[QueryTraceItem.model_validate(item) for item in items])
