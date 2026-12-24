from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.audit import AuditRepository
from app.services.llm import LlmClient, LlmError, LlmMessage, LlmUsage
from app.services.pii import PiiEntitySpan, PiiRedactor
from app.services.retrieval import HybridRetriever, MatchedBy, RetrievalMode, RetrievedChunk

logger = get_logger("app.rag")

StreamEventType = Literal["metadata", "token", "done", "error"]


@dataclass(frozen=True)
class CitationItem:
    """Citation referencing a retrieved document chunk (with redacted excerpt)."""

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


@dataclass(frozen=True)
class PiiRedactionSummary:
    """GDPR redaction summary attached to RAG responses and metadata events."""

    applied: bool
    total_redactions: int
    counts_by_type: dict[str, int]
    engine_mode: str
    entities: list[PiiEntitySpan]


@dataclass(frozen=True)
class RagTimings:
    """Latency breakdown per RAG stage in milliseconds."""

    retrieval_ms: float
    pii_ms: float
    llm_ms: float
    total_ms: float


@dataclass(frozen=True)
class RagAnswer:
    """Complete grounded RAG answer with citations, PII summary, usage, and timings."""

    request_id: str
    answer: str
    privacy_mode: str
    llm_provider: str
    model_name: str
    citations: list[CitationItem]
    pii_redaction: PiiRedactionSummary
    usage: LlmUsage
    timings: RagTimings


@dataclass(frozen=True)
class RagStreamEvent:
    """Structured event emitted over Server-Sent Events (SSE)."""

    event: StreamEventType
    data: dict[str, Any]


@dataclass(frozen=True)
class _PreparedRagContext:
    request_id: str
    messages: list[LlmMessage]
    citations: list[CitationItem]
    pii_summary: PiiRedactionSummary
    retrieval_ms: float
    pii_ms: float
    start_time: float


def build_rag_messages(
    redacted_query: str,
    redacted_chunks: Sequence[tuple[int, RetrievedChunk, str]],
    language: str = "de",
) -> list[LlmMessage]:
    """Build strictly grounded chat messages preserving citation indices and placeholders."""
    lang_hint = "German" if language == "de" else "English"
    system_prompt = (
        "You are a GDPR-compliant enterprise knowledge assistant. "
        "Answer ONLY using the numbered source passages provided in the user message. "
        "Cite every factual statement inline using [1], [2], etc. "
        "If the sources contain placeholders such as <PERSON_1>, <DE_IBAN_1>, or "
        "<EMAIL_ADDRESS_1>, keep them verbatim and never attempt to guess or reconstruct "
        "the redacted original values. "
        "If the provided sources do not contain enough information, state that clearly. "
        f"Respond concisely in {lang_hint}."
    )

    if redacted_chunks:
        context_lines = [
            f"[{idx}] ({chunk.filename}"
            f"{f', p.{chunk.page_number}' if chunk.page_number is not None else ''}) "
            f"{content}"
            for idx, chunk, content in redacted_chunks
        ]
        context_block = "\n\n".join(context_lines)
    else:
        context_block = "No relevant documents were retrieved."

    user_prompt = f"Sources:\n{context_block}\n\nQuestion: {redacted_query}"
    return [
        LlmMessage(role="system", content=system_prompt),
        LlmMessage(role="user", content=user_prompt),
    ]


class RagService:
    """Orchestrates hybrid retrieval, mandatory GDPR PII redaction, LLM calls, and auditing."""

    def __init__(
        self,
        retriever: HybridRetriever,
        pii_redactor: PiiRedactor,
        llm_client: LlmClient,
        audit_repo: AuditRepository,
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.pii_redactor = pii_redactor
        self.llm_client = llm_client
        self.audit_repo = audit_repo
        self.settings = settings

    def _should_redact(self) -> bool:
        # Defense-in-depth: external egress always enforces PII redaction.
        if (
            self.settings.privacy_mode == "external_redacted"
            or self.llm_client.provider == "openai"
        ):
            return True
        return self.settings.pii_redaction_enabled

    def _prepare(
        self,
        *,
        request_id: str,
        query: str,
        top_k: int,
        mode: RetrievalMode,
        document_ids: Sequence[uuid.UUID] | None,
        language: str,
    ) -> _PreparedRagContext:
        start_time = time.perf_counter()
        retrieval = self.retriever.search(
            query,
            top_k=top_k,
            mode=mode,
            document_ids=document_ids,
        )

        chunk_texts = [item.content for item in retrieval.results]
        should_redact = self._should_redact()

        if should_redact:
            redacted = self.pii_redactor.redact_rag_payload(
                query=query,
                chunk_texts=chunk_texts,
                language=language,
            )
            redacted_query = redacted.redacted_query
            safe_chunk_texts = redacted.redacted_chunks
            pii_ms = redacted.duration_ms
            pii_summary = PiiRedactionSummary(
                applied=True,
                total_redactions=redacted.total_redactions,
                counts_by_type=redacted.counts_by_type,
                engine_mode=redacted.engine_mode,
                entities=redacted.entities,
            )
            if redacted.counts_by_type:
                self.audit_repo.record_pii_redactions(
                    request_id=request_id,
                    direction="egress_prompt",
                    counts_by_type=redacted.counts_by_type,
                    privacy_mode=self.settings.privacy_mode,
                    provider=self.llm_client.provider,
                )
        else:
            redacted_query = query
            safe_chunk_texts = chunk_texts
            pii_ms = 0.0
            pii_summary = PiiRedactionSummary(
                applied=False,
                total_redactions=0,
                counts_by_type={},
                engine_mode=self.pii_redactor.engine_mode,
                entities=[],
            )

        indexed_chunks = [
            (idx, chunk, safe_text)
            for idx, (chunk, safe_text) in enumerate(
                zip(retrieval.results, safe_chunk_texts, strict=True),
                start=1,
            )
        ]
        citations = [
            CitationItem(
                index=idx,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                excerpt=safe_text[:400],
                rrf_score=chunk.rrf_score,
                matched_by=chunk.matched_by,
            )
            for idx, chunk, safe_text in indexed_chunks
        ]
        messages = build_rag_messages(redacted_query, indexed_chunks, language=language)

        return _PreparedRagContext(
            request_id=request_id,
            messages=messages,
            citations=citations,
            pii_summary=pii_summary,
            retrieval_ms=retrieval.retrieval_ms,
            pii_ms=pii_ms,
            start_time=start_time,
        )

    def _citation_to_dict(self, citation: CitationItem) -> dict[str, Any]:
        payload = asdict(citation)
        payload["chunk_id"] = str(citation.chunk_id)
        payload["document_id"] = str(citation.document_id)
        return payload

    async def answer(
        self,
        *,
        request_id: str,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        document_ids: Sequence[uuid.UUID] | None = None,
        language: str = "de",
        temperature: float = 0.1,
    ) -> RagAnswer:
        ctx = self._prepare(
            request_id=request_id,
            query=query,
            top_k=top_k,
            mode=mode,
            document_ids=document_ids,
            language=language,
        )

        llm_start = time.perf_counter()
        try:
            answer_text, usage = await self.llm_client.chat(ctx.messages, temperature=temperature)
        except LlmError:
            llm_ms = round((time.perf_counter() - llm_start) * 1000, 2)
            total_ms = round((time.perf_counter() - ctx.start_time) * 1000, 2)
            self.audit_repo.record_query_trace(
                request_id=ctx.request_id,
                privacy_mode=self.settings.privacy_mode,
                llm_provider=self.llm_client.provider,
                model_name=self.llm_client.model_name,
                prompt_tokens=0,
                completion_tokens=0,
                retrieval_ms=ctx.retrieval_ms,
                pii_ms=ctx.pii_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
                estimated_cost_usd=0.0,
                citation_count=len(ctx.citations),
                status="error",
            )
            raise

        llm_ms = round((time.perf_counter() - llm_start) * 1000, 2)
        total_ms = round((time.perf_counter() - ctx.start_time) * 1000, 2)

        self.audit_repo.record_query_trace(
            request_id=ctx.request_id,
            privacy_mode=self.settings.privacy_mode,
            llm_provider=self.llm_client.provider,
            model_name=self.llm_client.model_name,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            retrieval_ms=ctx.retrieval_ms,
            pii_ms=ctx.pii_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            estimated_cost_usd=usage.estimated_cost_usd,
            citation_count=len(ctx.citations),
            status="ok",
        )

        # Log operational metadata only — never log raw queries, answers, or PII.
        logger.info(
            "rag_answer_completed",
            request_id=ctx.request_id,
            privacy_mode=self.settings.privacy_mode,
            llm_provider=self.llm_client.provider,
            citation_count=len(ctx.citations),
            total_redactions=ctx.pii_summary.total_redactions,
            total_ms=total_ms,
        )

        return RagAnswer(
            request_id=ctx.request_id,
            answer=answer_text,
            privacy_mode=self.settings.privacy_mode,
            llm_provider=self.llm_client.provider,
            model_name=self.llm_client.model_name,
            citations=ctx.citations,
            pii_redaction=ctx.pii_summary,
            usage=usage,
            timings=RagTimings(
                retrieval_ms=ctx.retrieval_ms,
                pii_ms=ctx.pii_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
            ),
        )

    async def stream_answer(
        self,
        *,
        request_id: str,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        document_ids: Sequence[uuid.UUID] | None = None,
        language: str = "de",
        temperature: float = 0.1,
    ) -> AsyncIterator[RagStreamEvent]:
        ctx = self._prepare(
            request_id=request_id,
            query=query,
            top_k=top_k,
            mode=mode,
            document_ids=document_ids,
            language=language,
        )

        yield RagStreamEvent(
            event="metadata",
            data={
                "request_id": ctx.request_id,
                "privacy_mode": self.settings.privacy_mode,
                "llm_provider": self.llm_client.provider,
                "model_name": self.llm_client.model_name,
                "citations": [self._citation_to_dict(c) for c in ctx.citations],
                "pii_redaction": asdict(ctx.pii_summary),
            },
        )

        llm_start = time.perf_counter()
        usage = LlmUsage(prompt_tokens=0, completion_tokens=0, estimated_cost_usd=0.0)
        try:
            async for chunk in self.llm_client.stream_chat(ctx.messages, temperature=temperature):
                if chunk.delta:
                    yield RagStreamEvent(event="token", data={"delta": chunk.delta})
                if chunk.usage is not None:
                    usage = chunk.usage
        except LlmError as exc:
            llm_ms = round((time.perf_counter() - llm_start) * 1000, 2)
            total_ms = round((time.perf_counter() - ctx.start_time) * 1000, 2)
            self.audit_repo.record_query_trace(
                request_id=ctx.request_id,
                privacy_mode=self.settings.privacy_mode,
                llm_provider=self.llm_client.provider,
                model_name=self.llm_client.model_name,
                prompt_tokens=0,
                completion_tokens=0,
                retrieval_ms=ctx.retrieval_ms,
                pii_ms=ctx.pii_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
                estimated_cost_usd=0.0,
                citation_count=len(ctx.citations),
                status="error",
            )
            yield RagStreamEvent(event="error", data={"detail": str(exc)})
            return

        llm_ms = round((time.perf_counter() - llm_start) * 1000, 2)
        total_ms = round((time.perf_counter() - ctx.start_time) * 1000, 2)

        self.audit_repo.record_query_trace(
            request_id=ctx.request_id,
            privacy_mode=self.settings.privacy_mode,
            llm_provider=self.llm_client.provider,
            model_name=self.llm_client.model_name,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            retrieval_ms=ctx.retrieval_ms,
            pii_ms=ctx.pii_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            estimated_cost_usd=usage.estimated_cost_usd,
            citation_count=len(ctx.citations),
            status="ok",
        )

        logger.info(
            "rag_stream_completed",
            request_id=ctx.request_id,
            privacy_mode=self.settings.privacy_mode,
            llm_provider=self.llm_client.provider,
            citation_count=len(ctx.citations),
            total_redactions=ctx.pii_summary.total_redactions,
            total_ms=total_ms,
        )

        yield RagStreamEvent(
            event="done",
            data={
                "request_id": ctx.request_id,
                "usage": asdict(usage),
                "timings": asdict(
                    RagTimings(
                        retrieval_ms=ctx.retrieval_ms,
                        pii_ms=ctx.pii_ms,
                        llm_ms=llm_ms,
                        total_ms=total_ms,
                    )
                ),
                "citation_count": len(ctx.citations),
            },
        )
