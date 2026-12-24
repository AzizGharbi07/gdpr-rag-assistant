from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Document


class DocumentRepository:
    """Data access helpers for listing, inspecting, and deleting ingested documents."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def list_documents(self, limit: int = 50, offset: int = 0) -> tuple[list[Document], int]:
        total = int(self.session.execute(select(func.count(Document.id))).scalar_one())
        items = list(
            self.session.execute(
                select(Document)
                .order_by(Document.created_at.desc(), Document.filename.asc())
                .limit(limit)
                .offset(offset)
            ).scalars()
        )
        return items, total

    def get_document(self, document_id: uuid.UUID) -> Document | None:
        return self.session.execute(
            select(Document).where(Document.id == document_id)
        ).scalar_one_or_none()

    def delete_document(self, document_id: uuid.UUID) -> bool:
        doc = self.get_document(document_id)
        if doc is None:
            return False
        self.session.delete(doc)
        self.session.commit()
        return True
