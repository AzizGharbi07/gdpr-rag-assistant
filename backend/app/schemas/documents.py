from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentSummary(BaseModel):
    """Public metadata for an indexed document."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    source_path: str
    content_type: str
    sha256_hash: str
    language: str
    chunk_count: int
    status: str
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response returned after document upload (201 new, 200 deduplicated)."""

    document_id: uuid.UUID
    filename: str
    content_type: str
    sha256_hash: str
    language: str
    chunk_count: int
    status: str
    deduplicated: bool


class DocumentListResponse(BaseModel):
    """Paginated listing of ingested documents."""

    items: list[DocumentSummary]
    total: int
    limit: int
    offset: int
