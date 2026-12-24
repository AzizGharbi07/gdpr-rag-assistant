from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Document
from app.db.session import DEFAULT_DATABASE_URL, check_db_ready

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
