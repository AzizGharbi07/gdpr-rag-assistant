from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.pii import PiiEntitySpanSchema
from app.services.retrieval import MatchedBy, RetrievalMode


class ChatRequest(BaseModel):
    """Grounded RAG chat request (supports sync JSON and SSE streaming)."""

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    document_ids: list[uuid.UUID] | None = None
    language: Literal["de", "en"] = "de"
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def strip_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank.")
        return stripped


class CitationSchema(BaseModel):
    """Numbered citation pointing to a retrieved document chunk."""

    index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    excerpt: str
    rrf_score: float
    matched_by: MatchedBy


class PiiRedactionSummarySchema(BaseModel):
    """Summary of PII redactions applied before LLM egress."""

    applied: bool
    total_redactions: int
    counts_by_type: dict[str, int]
    engine_mode: str
    entities: list[PiiEntitySpanSchema]


class LlmUsageSchema(BaseModel):
    """LLM token usage and estimated cost in USD."""

    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


class RagTimingsSchema(BaseModel):
    """Latency breakdown per RAG pipeline stage."""

    retrieval_ms: float
    pii_ms: float
    llm_ms: float
    total_ms: float


class ChatResponse(BaseModel):
    """Complete grounded RAG chat response."""

    request_id: str
    answer: str
    privacy_mode: str
    llm_provider: str
    model_name: str
    citations: list[CitationSchema]
    pii_redaction: PiiRedactionSummarySchema
    usage: LlmUsageSchema
    timings: RagTimingsSchema
