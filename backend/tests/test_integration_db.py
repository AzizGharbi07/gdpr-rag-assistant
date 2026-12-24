from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Document, PiiAuditLog, QueryTrace
from app.db.session import DEFAULT_DATABASE_URL, check_db_ready
from app.services.audit import AuditRepository
from app.services.embeddings import MockEmbeddingClient
from app.services.ingestion import IngestionService
from app.services.retrieval import HybridRetriever

pytestmark = pytest.mark.integration


def test_database_ready_and_tables_exist() -> None:
    url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    engine = create_engine(url, pool_pre_ping=True)
    with Session(engine) as session:
        db_ok, pgvector_ok, detail = check_db_ready(session)
        assert db_ok is True, f"Database unavailable: {detail}"
        assert pgvector_ok is True, f"pgvector unavailable: {detail}"

        rows = session.execute(
            text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
        ).scalars()
        tables = set(rows)
        assert {"documents", "document_chunks", "pii_audit_logs", "query_traces"}.issubset(tables)


def test_documents_sha256_hash_enforces_idempotency() -> None:
    url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    engine = create_engine(url, pool_pre_ping=True)
    sample_hash = uuid.uuid4().hex + uuid.uuid4().hex

    with engine.connect() as conn:
        tx = conn.begin()
        try:
            with Session(bind=conn) as session:
                doc1 = Document(
                    filename="policy_v1.pdf",
                    source_path="/data/policy_v1.pdf",
                    sha256_hash=sample_hash,
                )
                session.add(doc1)
                session.flush()

                doc2 = Document(
                    filename="policy_v1_duplicate.pdf",
                    source_path="/data/policy_v1_duplicate.pdf",
                    sha256_hash=sample_hash,
                )
                session.add(doc2)
                with pytest.raises(IntegrityError):
                    session.flush()
        finally:
            tx.rollback()


def test_ingestion_and_hybrid_search_end_to_end() -> None:
    url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    engine = create_engine(url, pool_pre_ping=True)
    settings = Settings(
        _env_file=None,
        database_url=url,
        privacy_mode="local",
        llm_provider="mock",
        embedding_provider="mock",
    )
    embedder = MockEmbeddingClient(dimension=settings.embedding_dimension)
    marker = uuid.uuid4().hex[:10]

    doc1_bytes = (
        f"# Datenschutzrichtlinie {marker}\n\n"
        f"Aufbewahrungsfristen fuer steuerrelevante Belege betragen zehn Jahre gemaess HGB.\n"
    ).encode()
    doc2_bytes = (
        f"# Reisekostenordnung {marker}\n\n"
        f"Hotelkosten im Inland werden bis zu 150 Euro pro Nacht erstattet.\n"
    ).encode()

    created_ids: list[uuid.UUID] = []
    with Session(engine) as session:
        service = IngestionService(session=session, embedding_client=embedder, settings=settings)
        retriever = HybridRetriever(session=session, embedding_client=embedder, settings=settings)
        try:
            r1 = service.ingest_bytes(filename="datenschutz.md", content=doc1_bytes, language="de")
            created_ids.append(r1.document_id)
            assert r1.deduplicated is False
            assert r1.chunk_count >= 1

            r1_dup = service.ingest_bytes(
                filename="datenschutz_copy.md",
                content=doc1_bytes,
                language="de",
            )
            assert r1_dup.deduplicated is True
            assert r1_dup.document_id == r1.document_id

            r2 = service.ingest_bytes(filename="reisekosten.md", content=doc2_bytes, language="de")
            created_ids.append(r2.document_id)

            res = retriever.search(
                f"Aufbewahrungsfristen Belege {marker}",
                top_k=2,
                mode="hybrid",
                document_ids=created_ids,
            )
            assert res.results
            top = res.results[0]
            assert top.document_id == r1.document_id
            assert top.matched_by == "hybrid"
            assert top.vector_score is not None
            assert top.lexical_score is not None
        finally:
            for doc_id in created_ids:
                doc = session.get(Document, doc_id)
                if doc is not None:
                    session.delete(doc)
            session.commit()


def test_audit_repository_persists_pii_logs_and_query_traces() -> None:
    url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    engine = create_engine(url, pool_pre_ping=True)
    req_id = f"it-{uuid.uuid4().hex[:12]}"

    with Session(engine) as session:
        repo = AuditRepository(session=session)
        try:
            created_logs = repo.record_pii_redactions(
                request_id=req_id,
                direction="egress_prompt",
                counts_by_type={"DE_IBAN": 1, "EMAIL_ADDRESS": 2},
                privacy_mode="external_redacted",
                provider="openai",
            )
            assert len(created_logs) == 2

            trace = repo.record_query_trace(
                request_id=req_id,
                privacy_mode="external_redacted",
                llm_provider="openai",
                model_name="gpt-4o-mini",
                prompt_tokens=120,
                completion_tokens=45,
                retrieval_ms=10.5,
                pii_ms=3.2,
                llm_ms=250.0,
                total_ms=263.7,
                estimated_cost_usd=0.000045,
                citation_count=2,
                status="ok",
            )
            assert trace.request_id == req_id

            logs, totals = repo.list_pii_audit_logs(limit=20)
            assert any(log.request_id == req_id for log in logs)
            assert totals.get("DE_IBAN", 0) >= 1
            assert totals.get("EMAIL_ADDRESS", 0) >= 2

            traces = repo.list_query_traces(limit=20)
            assert any(item.request_id == req_id for item in traces)
        finally:
            session.query(PiiAuditLog).filter(PiiAuditLog.request_id == req_id).delete()
            session.query(QueryTrace).filter(QueryTrace.request_id == req_id).delete()
            session.commit()
