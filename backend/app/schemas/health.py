from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness probe response with active privacy posture metadata."""

    status: Literal["ok"]
    app: str
    version: str
    privacy_mode: str
    llm_provider: str
    embedding_provider: str
    pii_redaction_enabled: bool


class ReadinessResponse(BaseModel):
    """Readiness probe response reflecting database and pgvector availability."""

    status: Literal["ready", "degraded"]
    database: bool
    pgvector: bool
    privacy_mode: str
    detail: str | None = None
