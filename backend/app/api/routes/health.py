from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.db.session import check_db_ready, get_session_factory
from app.schemas.health import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


def get_app_settings(request: Request) -> Settings:
    """Resolve app-scoped settings, falling back to cached environment settings."""
    return getattr(request.app.state, "settings", None) or get_settings()


def get_db_readiness(request: Request) -> tuple[bool, bool, str | None]:
    """Check PostgreSQL connectivity and pgvector extension presence."""
    settings = get_app_settings(request)
    session = get_session_factory(settings.database_url)()
    try:
        return check_db_ready(session)
    finally:
        session.close()


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
def health(settings: Annotated[Settings, Depends(get_app_settings)]) -> HealthResponse:
    """Container liveness probe with zero external dependencies."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        privacy_mode=settings.privacy_mode,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        pii_redaction_enabled=settings.pii_redaction_enabled,
    )


@router.get("/ready", response_model=ReadinessResponse, status_code=status.HTTP_200_OK)
def ready(
    settings: Annotated[Settings, Depends(get_app_settings)],
    db_status: Annotated[tuple[bool, bool, str | None], Depends(get_db_readiness)],
) -> ReadinessResponse | JSONResponse:
    """Readiness probe verifying PostgreSQL connectivity and pgvector extension."""
    database_ok, pgvector_ok, detail = db_status
    is_ready = database_ok and pgvector_ok
    payload = ReadinessResponse(
        status="ready" if is_ready else "degraded",
        database=database_ok,
        pgvector=pgvector_ok,
        privacy_mode=settings.privacy_mode,
        detail=detail,
    )
    if is_ready:
        return payload
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )
