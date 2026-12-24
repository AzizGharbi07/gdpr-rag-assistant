from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.models import Document, DocumentChunk
from app.services.embeddings import EmbeddingClient

logger = get_logger("app.retrieval")

RetrievalMode = Literal["hybrid", "vector", "lexical"]
MatchedBy = Literal["hybrid", "vector", "lexical"]


@dataclass(frozen=True)
class RankedCandidate:
    """Single-modality ranked retrieval hit (vector or full-text)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    score: float
    rank: int


@dataclass(frozen=True)
class RetrievedChunk:
    """Fused retrieval hit with per-modality provenance and ranking metadata."""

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


@dataclass(frozen=True)
class RetrievalResponse:
    """Complete retrieval output including latency telemetry."""

    query: str
    mode: RetrievalMode
    retrieval_ms: float
    results: list[RetrievedChunk]


def reciprocal_rank_fusion(
    vector_hits: Sequence[RankedCandidate],
    lexical_hits: Sequence[RankedCandidate],
    *,
    k: int = 60,
    vector_weight: float = 0.5,
    lexical_weight: float = 0.5,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse vector and lexical ranked lists using weighted Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive.")
    if top_k <= 0:
        return []

    vector_by_id = {hit.chunk_id: hit for hit in vector_hits}
    lexical_by_id = {hit.chunk_id: hit for hit in lexical_hits}
    all_ids = set(vector_by_id.keys()) | set(lexical_by_id.keys())

    fused: list[RetrievedChunk] = []
    for chunk_id in all_ids:
        v_hit = vector_by_id.get(chunk_id)
        l_hit = lexical_by_id.get(chunk_id)
        base = v_hit or l_hit
        assert base is not None

        score = (vector_weight / (k + v_hit.rank) if v_hit else 0.0) + (
            lexical_weight / (k + l_hit.rank) if l_hit else 0.0
        )

        if v_hit and l_hit:
            matched_by: MatchedBy = "hybrid"
        elif v_hit:
            matched_by = "vector"
        else:
            matched_by = "lexical"

        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                document_id=base.document_id,
                filename=base.filename,
                chunk_index=base.chunk_index,
                page_number=base.page_number,
                section_title=base.section_title,
                content=base.content,
                rrf_score=round(score, 8),
                vector_score=round(v_hit.score, 6) if v_hit else None,
                vector_rank=v_hit.rank if v_hit else None,
                lexical_score=round(l_hit.score, 6) if l_hit else None,
                lexical_rank=l_hit.rank if l_hit else None,
                matched_by=matched_by,
            )
        )

    fused.sort(
        key=lambda item: (
            item.rrf_score,
            item.vector_score if item.vector_score is not None else -1.0,
            item.lexical_score if item.lexical_score is not None else -1.0,
            -item.chunk_index,
        ),
        reverse=True,
    )
    return fused[:top_k]


class HybridRetriever:
    """PostgreSQL hybrid retriever combining pgvector cosine search and full-text ts_rank_cd."""

    def __init__(
        self,
        session: Session,
        embedding_client: EmbeddingClient,
        settings: Settings,
    ) -> None:
        self.session = session
        self.embedding_client = embedding_client
        self.settings = settings

    def _search_vector(
        self,
        query: str,
        limit: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedCandidate]:
        query_vec = self.embedding_client.embed_query(query)
        distance = DocumentChunk.embedding.cosine_distance(query_vec)

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.chunk_index,
                DocumentChunk.page_number,
                DocumentChunk.section_title,
                DocumentChunk.content,
                distance.label("distance"),
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(distance.asc())
            .limit(limit)
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

        rows = self.session.execute(stmt).all()
        return [
            RankedCandidate(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                section_title=row.section_title,
                content=row.content,
                score=float(1.0 - row.distance),
                rank=idx,
            )
            for idx, row in enumerate(rows, start=1)
        ]

    def _search_lexical(
        self,
        query: str,
        limit: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedCandidate]:
        ts_query = func.websearch_to_tsquery("simple", query)
        rank_expr = func.ts_rank_cd(DocumentChunk.content_tsv, ts_query)

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.chunk_index,
                DocumentChunk.page_number,
                DocumentChunk.section_title,
                DocumentChunk.content,
                rank_expr.label("lexical_score"),
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(DocumentChunk.content_tsv.op("@@")(ts_query))
            .order_by(rank_expr.desc())
            .limit(limit)
        )
        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

        rows = self.session.execute(stmt).all()
        return [
            RankedCandidate(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                section_title=row.section_title,
                content=row.content,
                score=float(row.lexical_score),
                rank=idx,
            )
            for idx, row in enumerate(rows, start=1)
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        document_ids: Sequence[uuid.UUID] | None = None,
        vector_weight: float = 0.5,
        lexical_weight: float = 0.5,
    ) -> RetrievalResponse:
        start = time.perf_counter()
        candidate_limit = max(top_k, top_k * self.settings.retrieval_candidate_multiplier)

        vector_hits: list[RankedCandidate] = []
        lexical_hits: list[RankedCandidate] = []

        if mode in ("hybrid", "vector"):
            vector_hits = self._search_vector(
                query, limit=candidate_limit, document_ids=document_ids
            )
        if mode in ("hybrid", "lexical"):
            lexical_hits = self._search_lexical(
                query,
                limit=candidate_limit,
                document_ids=document_ids,
            )

        effective_vector_weight = 1.0 if mode == "vector" else vector_weight
        effective_lexical_weight = 1.0 if mode == "lexical" else lexical_weight

        results = reciprocal_rank_fusion(
            vector_hits,
            lexical_hits,
            k=self.settings.retrieval_rrf_k,
            vector_weight=effective_vector_weight,
            lexical_weight=effective_lexical_weight,
            top_k=top_k,
        )
        retrieval_ms = round((time.perf_counter() - start) * 1000, 2)

        # Intentionally omit raw query text from logs to avoid leaking PII.
        logger.info(
            "hybrid_search_completed",
            mode=mode,
            top_k=top_k,
            result_count=len(results),
            retrieval_ms=retrieval_ms,
        )

        return RetrievalResponse(
            query=query,
            mode=mode,
            retrieval_ms=retrieval_ms,
            results=results,
        )
