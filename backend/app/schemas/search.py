from __future__ import annotations

import uuid

from pydantic import BaseModel, Field, field_validator, model_validator

from app.services.retrieval import MatchedBy, RetrievalMode


class SearchRequest(BaseModel):
    """Hybrid search request supporting vector, lexical, and RRF modes."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = "hybrid"
    document_ids: list[uuid.UUID] | None = None
    vector_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    lexical_weight: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def strip_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank.")
        return stripped

    @model_validator(mode="after")
    def validate_weights(self) -> SearchRequest:
        if self.mode == "hybrid" and (self.vector_weight + self.lexical_weight) <= 0.0:
            raise ValueError("At least one of vector_weight or lexical_weight must be > 0.")
        return self


class SearchResultItem(BaseModel):
    """Single retrieved chunk with citation metadata and score breakdown."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    rrf_score: float
    vector_score: float | None
    vector_rank: int | None
    lexical_score: float | None
    lexical_rank: int | None
    matched_by: MatchedBy


class SearchResponse(BaseModel):
    """Ranked search results and retrieval latency telemetry."""

    query: str
    mode: RetrievalMode
    retrieval_ms: float
    results: list[SearchResultItem]
