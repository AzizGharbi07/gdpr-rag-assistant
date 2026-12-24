from __future__ import annotations

import os
from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_DATABASE_URL = "postgresql+psycopg://rag_app:change_me_app@localhost:5432/gdpr_rag"


def create_db_engine(database_url: str) -> Engine:
    """Create a synchronous SQLAlchemy engine with connection liveness checks."""
    return create_engine(database_url, pool_pre_ping=True)


@lru_cache
def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    return create_db_engine(url)


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    return sessionmaker(
        bind=get_engine(database_url),
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def check_db_ready(session: Session) -> tuple[bool, bool, str | None]:
    """Check database connectivity and pgvector extension availability."""
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        return False, False, str(exc)

    try:
        has_vector = bool(
            session.execute(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            ).scalar()
        )
    except SQLAlchemyError as exc:
        return True, False, str(exc)

    if not has_vector:
        return True, False, "pgvector extension missing"

    return True, True, None
