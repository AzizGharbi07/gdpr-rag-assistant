from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_document_repository,
    get_hybrid_retriever,
    get_ingestion_service,
)
from app.core.config import Settings
from app.main import create_app
from app.services.ingestion import (
    EmptyDocumentError,
    IngestionResult,
    UnsupportedFileTypeError,
)
from app.services.retrieval import RetrievalResponse, RetrievedChunk


def _sample_doc_obj(doc_id: uuid.UUID) -> SimpleNamespace:
    now = datetime.now(tz=UTC)
    return SimpleNamespace(
        id=doc_id,
        filename="policy.md",
        source_path="policy.md",
        content_type="text/markdown",
        sha256_hash="a" * 64,
        language="de",
        chunk_count=3,
        status="indexed",
        created_at=now,
        updated_at=now,
    )


def test_upload_new_and_deduplicated_document(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    doc_id = uuid.uuid4()
    service = MagicMock()
    service.ingest_bytes.side_effect = [
        IngestionResult(
            document_id=doc_id,
            filename="policy.md",
            source_path="policy.md",
            content_type="text/markdown",
            sha256_hash="a" * 64,
            language="de",
            chunk_count=2,
            status="indexed",
            deduplicated=False,
        ),
        IngestionResult(
            document_id=doc_id,
            filename="policy.md",
            source_path="policy.md",
            content_type="text/markdown",
            sha256_hash="a" * 64,
            language="de",
            chunk_count=2,
            status="indexed",
            deduplicated=True,
        ),
    ]
    app.dependency_overrides[get_ingestion_service] = lambda: service
    client = TestClient(app)

    resp_new = client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy.md", b"# Policy\n\nContent.", "text/markdown")},
        data={"language": "de"},
    )
    assert resp_new.status_code == 201
    assert resp_new.json()["deduplicated"] is False
    assert resp_new.json()["document_id"] == str(doc_id)

    resp_dup = client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy.md", b"# Policy\n\nContent.", "text/markdown")},
    )
    assert resp_dup.status_code == 200
    assert resp_dup.json()["deduplicated"] is True


def test_upload_error_mappings(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"max_upload_bytes": 100})
    app = create_app(settings=settings)
    service = MagicMock()
    app.dependency_overrides[get_ingestion_service] = lambda: service
    client = TestClient(app)

    resp_large = client.post(
        "/api/v1/documents/upload",
        files={"file": ("huge.txt", b"x" * 101, "text/plain")},
    )
    assert resp_large.status_code == 413

    service.ingest_bytes.side_effect = UnsupportedFileTypeError("unsupported")
    resp_unsup = client.post(
        "/api/v1/documents/upload",
        files={"file": ("bad.exe", b"abc", "application/octet-stream")},
    )
    assert resp_unsup.status_code == 415

    service.ingest_bytes.side_effect = EmptyDocumentError("empty")
    resp_empty = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"   ", "text/plain")},
    )
    assert resp_empty.status_code == 400


def test_list_get_and_delete_documents(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    doc_id = uuid.uuid4()
    repo = MagicMock()
    repo.list_documents.return_value = ([_sample_doc_obj(doc_id)], 1)
    repo.get_document.side_effect = lambda target: (
        _sample_doc_obj(doc_id) if target == doc_id else None
    )
    repo.delete_document.side_effect = lambda target: target == doc_id
    app.dependency_overrides[get_document_repository] = lambda: repo
    client = TestClient(app)

    resp_list = client.get("/api/v1/documents?limit=10&offset=0")
    assert resp_list.status_code == 200
    assert resp_list.json()["total"] == 1
    assert resp_list.json()["items"][0]["id"] == str(doc_id)

    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200
    assert client.get(f"/api/v1/documents/{uuid.uuid4()}").status_code == 404

    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    assert client.delete(f"/api/v1/documents/{uuid.uuid4()}").status_code == 404


def test_search_endpoint_returns_results_and_validates_payload(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    chunk_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    retriever = MagicMock()
    retriever.search.return_value = RetrievalResponse(
        query="DSGVO Fristen",
        mode="hybrid",
        retrieval_ms=12.4,
        results=[
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                filename="policy.md",
                chunk_index=0,
                page_number=1,
                section_title="Fristen",
                content="Aufbewahrungsfrist 10 Jahre.",
                rrf_score=0.01639344,
                vector_score=0.84,
                vector_rank=1,
                lexical_score=0.62,
                lexical_rank=1,
                matched_by="hybrid",
            )
        ],
    )
    app.dependency_overrides[get_hybrid_retriever] = lambda: retriever
    client = TestClient(app)

    resp = client.post("/api/v1/search", json={"query": "DSGVO Fristen", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "hybrid"
    assert body["results"][0]["matched_by"] == "hybrid"
    assert body["results"][0]["chunk_id"] == str(chunk_id)

    assert client.post("/api/v1/search", json={"query": "   "}).status_code == 422
    assert (
        client.post(
            "/api/v1/search",
            json={"query": "ok", "mode": "hybrid", "vector_weight": 0.0, "lexical_weight": 0.0},
        ).status_code
        == 422
    )
