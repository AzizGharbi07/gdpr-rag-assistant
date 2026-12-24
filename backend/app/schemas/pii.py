from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PiiEntitySpanSchema(BaseModel):
    """Audit-safe span metadata for a detected PII entity (no raw PII value)."""

    entity_type: str
    start: int
    end: int
    score: float
    placeholder: str


class PiiRedactRequest(BaseModel):
    """Request to preview GDPR PII detection and redaction on arbitrary text."""

    text: str = Field(min_length=1, max_length=20000)
    language: Literal["de", "en"] = "de"

    @field_validator("text")
    @classmethod
    def ensure_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank.")
        return value


class PiiRedactResponse(BaseModel):
    """Redacted text and audit-safe detection metadata."""

    redacted_text: str
    entities: list[PiiEntitySpanSchema]
    counts_by_type: dict[str, int]
    total_redactions: int
    duration_ms: float
    engine_mode: str


class PiiAuditLogItem(BaseModel):
    """Persisted GDPR PII redaction audit record (metadata only)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    request_id: str
    direction: str
    entity_type: str
    redaction_count: int
    privacy_mode: str
    provider: str
    created_at: datetime


class PiiAuditSummaryResponse(BaseModel):
    """Recent PII audit log records plus cumulative totals by entity type."""

    items: list[PiiAuditLogItem]
    totals_by_entity_type: dict[str, int]


class QueryTraceItem(BaseModel):
    """Persisted observability trace for a single RAG query."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    request_id: str
    privacy_mode: str
    llm_provider: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    retrieval_ms: float
    pii_ms: float
    llm_ms: float
    total_ms: float
    estimated_cost_usd: float
    citation_count: int
    status: str
    created_at: datetime


class QueryTraceListResponse(BaseModel):
    """Recent RAG query traces."""

    items: list[QueryTraceItem]
