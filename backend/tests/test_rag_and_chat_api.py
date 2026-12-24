from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.api.dependencies import get_audit_repository, get_rag_service
from app.core.config import Settings
from app.main import create_app
from app.services.llm import LlmChunk, LlmMessage, LlmUsage, MockLlmClient
from app.services.pii import get_pii_redactor
from app.services.rag import RagService
from app.services.retrieval import RetrievalResponse, RetrievedChunk


class _SpyLlmClient:
    def __init__(self) -> None:
        self.provider = "openai"
        self.model_name = "gpt-4o-mini"
        self.captured_messages: list[LlmMessage] = []

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LlmChunk]:
        _ = temperature
        self.captured_messages = list(messages)
        yield LlmChunk(delta="Safe answer for <PERSON_1> [1]")
        yield LlmChunk(
            delta="",
            done=True,
            usage=LlmUsage(prompt_tokens=20, completion_tokens=6, estimated_cost_usd=0.000007),
        )

    async def chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> tuple[str, LlmUsage]:
        parts: list[str] = []
        usage = LlmUsage(prompt_tokens=0, completion_tokens=0, estimated_cost_usd=0.0)
        async for chunk in self.stream_chat(messages, temperature=temperature):
            if chunk.delta:
                parts.append(chunk.delta)
            if chunk.usage is not None:
                usage = chunk.usage
        return "".join(parts), usage


def _sample_retrieval() -> RetrievalResponse:
    return RetrievalResponse(
        query="raw query",
        mode="hybrid",
        retrieval_ms=8.5,
        results=[
            RetrievedChunk(
                chunk_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                filename="vertrag.md",
                chunk_index=0,
                page_number=1,
                section_title="Zahlungsdaten",
                content=(
                    "Zahlung an Herr Max Mustermann, Email max@example.de, "
                    "IBAN DE89 3704 0044 0532 0130 00."
                ),
                rrf_score=0.0163,
                vector_score=0.91,
                vector_rank=1,
                lexical_score=0.77,
                lexical_rank=1,
                matched_by="hybrid",
            )
        ],
    )


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        if event_name and data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


def test_rag_service_enforces_gdpr_redaction_before_external_egress() -> None:
    settings = Settings(
        _env_file=None,
        privacy_mode="external_redacted",
        llm_provider="openai",
        embedding_provider="mock",
        pii_redaction_enabled=True,
        openai_api_key="sk-test-key",
    )
    retriever = MagicMock()
    retriever.search.return_value = _sample_retrieval()
    audit_repo = MagicMock()
    spy_llm = _SpyLlmClient()

    service = RagService(
        retriever=retriever,
        pii_redactor=get_pii_redactor(0.5),
        llm_client=spy_llm,
        audit_repo=audit_repo,
        settings=settings,
    )

    answer = asyncio.run(
        service.answer(
            request_id="req-gdpr-1",
            query="Bitte pruefen Sie die IBAN DE89 3704 0044 0532 0130 00 fuer max@example.de.",
            language="de",
        )
    )

    prompt_text = "\n".join(m.content for m in spy_llm.captured_messages)
    for secret in ("Max Mustermann", "max@example.de", "DE89 3704 0044 0532 0130 00"):
        assert secret not in prompt_text
        assert secret not in answer.citations[0].excerpt

    assert "<PERSON_1>" in prompt_text
    assert "<EMAIL_ADDRESS_1>" in prompt_text
    assert "<DE_IBAN_1>" in prompt_text
    assert answer.pii_redaction.applied is True
    assert answer.pii_redaction.total_redactions >= 5
    audit_repo.record_pii_redactions.assert_called_once()
    audit_repo.record_query_trace.assert_called_once()


def test_chat_and_sse_stream_endpoints(test_settings: Settings) -> None:
    retriever = MagicMock()
    retriever.search.return_value = _sample_retrieval()
    audit_repo = MagicMock()
    service = RagService(
        retriever=retriever,
        pii_redactor=get_pii_redactor(0.5),
        llm_client=MockLlmClient(),
        audit_repo=audit_repo,
        settings=test_settings,
    )

    app = create_app(settings=test_settings)
    app.dependency_overrides[get_rag_service] = lambda: service
    client = TestClient(app)

    resp = client.post(
        "/api/v1/chat",
        json={"query": "Zahlungsdaten fuer Herr Max Mustermann", "language": "de"},
        headers={"X-Request-ID": "req-chat-1"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req-chat-1"
    assert "[1]" in body["answer"]
    assert body["pii_redaction"]["applied"] is True
    assert len(body["citations"]) == 1
    assert "Max Mustermann" not in body["citations"][0]["excerpt"]

    stream_resp = client.post(
        "/api/v1/chat/stream",
        json={"query": "Zahlungsdaten?", "language": "de"},
        headers={"X-Request-ID": "req-stream-1"},
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse_events(stream_resp.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "metadata"
    assert "token" in event_names
    assert event_names[-1] == "done"
    assert events[0][1]["request_id"] == "req-stream-1"


def test_pii_redact_and_audit_endpoints(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    audit_repo = MagicMock()
    now = datetime.now(tz=UTC)
    audit_repo.list_pii_audit_logs.return_value = (
        [
            SimpleNamespace(
                id=uuid.uuid4(),
                request_id="req-1",
                direction="egress_prompt",
                entity_type="DE_IBAN",
                redaction_count=2,
                privacy_mode="local",
                provider="mock",
                created_at=now,
            )
        ],
        {"DE_IBAN": 2},
    )
    audit_repo.list_query_traces.return_value = [
        SimpleNamespace(
            id=uuid.uuid4(),
            request_id="req-1",
            privacy_mode="local",
            llm_provider="mock",
            model_name="mock-gdpr-llm",
            prompt_tokens=40,
            completion_tokens=18,
            retrieval_ms=5.0,
            pii_ms=2.0,
            llm_ms=1.0,
            total_ms=8.0,
            estimated_cost_usd=0.0,
            citation_count=1,
            status="ok",
            created_at=now,
        )
    ]
    app.dependency_overrides[get_audit_repository] = lambda: audit_repo
    client = TestClient(app)

    pii_resp = client.post(
        "/api/v1/pii/redact",
        json={"text": "Email max@example.de, IBAN DE89 3704 0044 0532 0130 00", "language": "de"},
    )
    assert pii_resp.status_code == 200
    pii_data = pii_resp.json()
    assert "max@example.de" not in pii_data["redacted_text"]
    assert pii_data["counts_by_type"]["DE_IBAN"] == 1
    assert pii_data["counts_by_type"]["EMAIL_ADDRESS"] == 1

    audit_pii = client.get("/api/v1/audit/pii")
    assert audit_pii.status_code == 200
    assert audit_pii.json()["totals_by_entity_type"] == {"DE_IBAN": 2}

    audit_traces = client.get("/api/v1/audit/traces")
    assert audit_traces.status_code == 200
    assert audit_traces.json()["items"][0]["request_id"] == "req-1"
