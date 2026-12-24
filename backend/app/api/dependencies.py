from __future__ import annotations

from collections.abc import Generator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_session_factory
from app.services.audit import AuditRepository
from app.services.documents import DocumentRepository
from app.services.embeddings import EmbeddingClient, get_embedding_client
from app.services.ingestion import IngestionService
from app.services.llm import LlmClient, get_llm_client
from app.services.pii import PiiRedactor, get_pii_redactor
from app.services.rag import RagService
from app.services.retrieval import HybridRetriever


def get_app_settings(request: Request) -> Settings:
    """Resolve app-scoped settings, falling back to cached environment settings."""
    return getattr(request.app.state, "settings", None) or get_settings()


def get_db_session(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session bound to the configured database URL."""
    session = get_session_factory(settings.database_url)()
    try:
        yield session
    finally:
        session.close()


def get_app_embedding_client(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> EmbeddingClient:
    """Build the configured embedding provider client."""
    return get_embedding_client(settings)


def get_app_pii_redactor(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> PiiRedactor:
    """Return the cached Presidio PII redactor configured with the threshold."""
    return get_pii_redactor(score_threshold=settings.pii_score_threshold)


def get_app_llm_client(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> LlmClient:
    """Build the configured async LLM client."""
    return get_llm_client(settings)


def get_ingestion_service(
    session: Annotated[Session, Depends(get_db_session)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_app_embedding_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> IngestionService:
    """Provide the document ingestion service."""
    return IngestionService(session=session, embedding_client=embedding_client, settings=settings)


def get_document_repository(
    session: Annotated[Session, Depends(get_db_session)],
) -> DocumentRepository:
    """Provide the document repository."""
    return DocumentRepository(session=session)


def get_audit_repository(
    session: Annotated[Session, Depends(get_db_session)],
) -> AuditRepository:
    """Provide the GDPR audit and query trace repository."""
    return AuditRepository(session=session)


def get_hybrid_retriever(
    session: Annotated[Session, Depends(get_db_session)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_app_embedding_client)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> HybridRetriever:
    """Provide the hybrid full-text + vector retriever."""
    return HybridRetriever(session=session, embedding_client=embedding_client, settings=settings)


def get_rag_service(
    retriever: Annotated[HybridRetriever, Depends(get_hybrid_retriever)],
    pii_redactor: Annotated[PiiRedactor, Depends(get_app_pii_redactor)],
    llm_client: Annotated[LlmClient, Depends(get_app_llm_client)],
    audit_repo: Annotated[AuditRepository, Depends(get_audit_repository)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RagService:
    """Provide the grounded, GDPR-aware RAG orchestrator."""
    return RagService(
        retriever=retriever,
        pii_redactor=pii_redactor,
        llm_client=llm_client,
        audit_repo=audit_repo,
        settings=settings,
    )
