from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_hybrid_retriever
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from app.services.embeddings import EmbeddingError
from app.services.retrieval import HybridRetriever

router = APIRouter(prefix="/api/v1/search", tags=["search"])


@router.post(
    "",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_502_BAD_GATEWAY: {"description": "Embedding provider error"},
    },
)
def search_documents(
    payload: SearchRequest,
    retriever: Annotated[HybridRetriever, Depends(get_hybrid_retriever)],
) -> SearchResponse:
    """Execute hybrid (pgvector + full-text RRF), vector-only, or lexical-only search."""
    try:
        result = retriever.search(
            payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
            document_ids=payload.document_ids,
            vector_weight=payload.vector_weight,
            lexical_weight=payload.lexical_weight,
        )
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return SearchResponse(
        query=result.query,
        mode=result.mode,
        retrieval_ms=result.retrieval_ms,
        results=[
            SearchResultItem(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                filename=item.filename,
                chunk_index=item.chunk_index,
                page_number=item.page_number,
                section_title=item.section_title,
                content=item.content,
                rrf_score=item.rrf_score,
                vector_score=item.vector_score,
                vector_rank=item.vector_rank,
                lexical_score=item.lexical_score,
                lexical_rank=item.lexical_rank,
                matched_by=item.matched_by,
            )
            for item in result.results
        ],
    )
