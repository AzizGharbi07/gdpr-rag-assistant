from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_rag_service
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    CitationSchema,
    LlmUsageSchema,
    PiiRedactionSummarySchema,
    RagTimingsSchema,
)
from app.schemas.pii import PiiEntitySpanSchema
from app.services.embeddings import EmbeddingError
from app.services.llm import LlmError
from app.services.rag import RagService

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


def _resolve_request_id(request: Request) -> str:
    return (
        getattr(request.state, "request_id", None)
        or request.headers.get("X-Request-ID")
        or str(uuid.uuid4())
    )


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_502_BAD_GATEWAY: {"description": "Embedding or LLM provider error"},
    },
)
async def chat(
    payload: ChatRequest,
    request: Request,
    rag_service: Annotated[RagService, Depends(get_rag_service)],
) -> ChatResponse:
    """Generate a grounded, PII-redacted RAG answer with clickable citations."""
    request_id = _resolve_request_id(request)
    try:
        result = await rag_service.answer(
            request_id=request_id,
            query=payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
            document_ids=payload.document_ids,
            language=payload.language,
            temperature=payload.temperature,
        )
    except (EmbeddingError, LlmError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return ChatResponse(
        request_id=result.request_id,
        answer=result.answer,
        privacy_mode=result.privacy_mode,
        llm_provider=result.llm_provider,
        model_name=result.model_name,
        citations=[
            CitationSchema(
                index=c.index,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                section_title=c.section_title,
                excerpt=c.excerpt,
                rrf_score=c.rrf_score,
                matched_by=c.matched_by,
            )
            for c in result.citations
        ],
        pii_redaction=PiiRedactionSummarySchema(
            applied=result.pii_redaction.applied,
            total_redactions=result.pii_redaction.total_redactions,
            counts_by_type=result.pii_redaction.counts_by_type,
            engine_mode=result.pii_redaction.engine_mode,
            entities=[
                PiiEntitySpanSchema(
                    entity_type=s.entity_type,
                    start=s.start,
                    end=s.end,
                    score=s.score,
                    placeholder=s.placeholder,
                )
                for s in result.pii_redaction.entities
            ],
        ),
        usage=LlmUsageSchema(
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            estimated_cost_usd=result.usage.estimated_cost_usd,
        ),
        timings=RagTimingsSchema(
            retrieval_ms=result.timings.retrieval_ms,
            pii_ms=result.timings.pii_ms,
            llm_ms=result.timings.llm_ms,
            total_ms=result.timings.total_ms,
        ),
    )


@router.post("/stream", status_code=status.HTTP_200_OK)
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    rag_service: Annotated[RagService, Depends(get_rag_service)],
) -> StreamingResponse:
    """Stream grounded RAG responses as Server-Sent Events (metadata, token, done, error)."""
    request_id = _resolve_request_id(request)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event in rag_service.stream_answer(
                request_id=request_id,
                query=payload.query,
                top_k=payload.top_k,
                mode=payload.mode,
                document_ids=payload.document_ids,
                language=payload.language,
                temperature=payload.temperature,
            ):
                serialized = json.dumps(event.data, default=str)
                yield f"event: {event.event}\ndata: {serialized}\n\n"
        except EmbeddingError as exc:
            error_payload = json.dumps({"detail": str(exc)})
            yield f"event: error\ndata: {error_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
