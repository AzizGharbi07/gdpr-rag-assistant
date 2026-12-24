from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.models import Document, DocumentChunk
from app.services.embeddings import EmbeddingClient
from app.services.ingestion.chunker import ChunkDraft, chunk_sections
from app.services.ingestion.exceptions import DocumentTooLargeError
from app.services.ingestion.parsers import parse_document

logger = get_logger("app.ingestion")


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after ingesting (or deduplicating) a document."""

    document_id: uuid.UUID
    filename: str
    source_path: str
    content_type: str
    sha256_hash: str
    language: str
    chunk_count: int
    status: str
    deduplicated: bool


def _embed_in_batches(
    embedding_client: EmbeddingClient,
    chunks: list[ChunkDraft],
    batch_size: int,
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch_texts = [chunk.content for chunk in chunks[start : start + batch_size]]
        vectors.extend(embedding_client.embed_texts(batch_texts))
    return vectors


class IngestionService:
    """Idempotent ingestion pipeline: validate -> hash -> parse -> chunk -> embed -> store."""

    def __init__(
        self,
        session: Session,
        embedding_client: EmbeddingClient,
        settings: Settings,
    ) -> None:
        self.session = session
        self.embedding_client = embedding_client
        self.settings = settings

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        source_path: str | None = None,
        content_type: str | None = None,
        language: str = "de",
        metadata: dict[str, Any] | None = None,
        force_reindex: bool = False,
    ) -> IngestionResult:
        if len(content) > self.settings.max_upload_bytes:
            raise DocumentTooLargeError(
                f"File '{filename}' exceeds max allowed size of "
                f"{self.settings.max_upload_bytes} bytes."
            )

        sha256_hash = hashlib.sha256(content).hexdigest()
        resolved_source = source_path or filename

        existing = self.session.execute(
            select(Document).where(Document.sha256_hash == sha256_hash)
        ).scalar_one_or_none()

        if existing is not None and existing.status == "indexed" and not force_reindex:
            logger.info(
                "document_ingested",
                document_id=str(existing.id),
                filename=existing.filename,
                chunk_count=existing.chunk_count,
                deduplicated=True,
                sha256_prefix=sha256_hash[:12],
            )
            return IngestionResult(
                document_id=existing.id,
                filename=existing.filename,
                source_path=existing.source_path,
                content_type=existing.content_type,
                sha256_hash=existing.sha256_hash,
                language=existing.language,
                chunk_count=existing.chunk_count,
                status=existing.status,
                deduplicated=True,
            )

        parsed = parse_document(filename=filename, content=content, content_type=content_type)
        chunks = chunk_sections(
            parsed.sections,
            chunk_size_chars=self.settings.chunk_size_chars,
            chunk_overlap_chars=self.settings.chunk_overlap_chars,
        )
        embeddings = _embed_in_batches(
            self.embedding_client,
            chunks,
            batch_size=self.settings.embedding_batch_size,
        )

        doc_metadata = dict(metadata or {})

        if existing is not None:
            existing.filename = parsed.filename
            existing.source_path = resolved_source
            existing.content_type = parsed.content_type
            existing.language = language
            existing.chunk_count = len(chunks)
            existing.status = "indexed"
            existing.metadata_json = doc_metadata
            existing.chunks.clear()
            self.session.flush()
            doc = existing
        else:
            doc = Document(
                filename=parsed.filename,
                source_path=resolved_source,
                content_type=parsed.content_type,
                sha256_hash=sha256_hash,
                language=language,
                chunk_count=len(chunks),
                status="indexed",
                metadata_json=doc_metadata,
            )
            self.session.add(doc)
            self.session.flush()

        for draft, vector in zip(chunks, embeddings, strict=True):
            doc.chunks.append(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=draft.chunk_index,
                    page_number=draft.page_number,
                    section_title=draft.section_title,
                    content=draft.content,
                    embedding=vector,
                    token_count=draft.token_count,
                    metadata_json={},
                )
            )

        self.session.commit()
        self.session.refresh(doc)

        logger.info(
            "document_ingested",
            document_id=str(doc.id),
            filename=doc.filename,
            chunk_count=doc.chunk_count,
            deduplicated=False,
            sha256_prefix=sha256_hash[:12],
        )

        return IngestionResult(
            document_id=doc.id,
            filename=doc.filename,
            source_path=doc.source_path,
            content_type=doc.content_type,
            sha256_hash=doc.sha256_hash,
            language=doc.language,
            chunk_count=doc.chunk_count,
            status=doc.status,
            deduplicated=False,
        )

    def ingest_file(
        self,
        path: Path,
        *,
        language: str = "de",
        force_reindex: bool = False,
    ) -> IngestionResult:
        content = path.read_bytes()
        return self.ingest_bytes(
            filename=path.name,
            content=content,
            source_path=str(path),
            language=language,
            force_reindex=force_reindex,
        )
