from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import UniqueConstraint

from app.db import Base


def test_expected_tables_registered_on_metadata() -> None:
    expected = {"documents", "document_chunks", "pii_audit_logs", "query_traces"}
    assert expected.issubset(Base.metadata.tables.keys())


def test_documents_sha256_hash_is_unique() -> None:
    table = Base.metadata.tables["documents"]
    sha_col = table.c["sha256_hash"]
    assert sha_col.unique is True


def test_document_chunks_indexes_and_unique_constraint() -> None:
    table = Base.metadata.tables["document_chunks"]
    indexes = {idx.name: idx for idx in table.indexes}

    assert "ix_document_chunks_content_tsv" in indexes
    assert indexes["ix_document_chunks_content_tsv"].dialect_options["postgresql"]["using"] == "gin"

    assert "ix_document_chunks_embedding_hnsw" in indexes
    assert (
        indexes["ix_document_chunks_embedding_hnsw"].dialect_options["postgresql"]["using"]
        == "hnsw"
    )

    unique_col_sets = {
        tuple(col.name for col in constraint.columns)
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    assert ("document_id", "chunk_index") in unique_col_sets


def test_pii_audit_logs_stores_no_raw_pii_columns() -> None:
    columns = set(Base.metadata.tables["pii_audit_logs"].columns.keys())
    forbidden_names = {"raw_text", "pii_value", "original_text", "content", "prompt", "query"}
    assert columns.isdisjoint(forbidden_names)
    assert {"request_id", "direction", "entity_type", "redaction_count"}.issubset(columns)


def test_alembic_script_directory_has_initial_head() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    alembic_ini = repo_root / "backend" / "alembic.ini"
    cfg = Config(str(alembic_ini))
    script = ScriptDirectory.from_config(cfg)
    assert script.get_current_head() == "0001_initial_schema"
