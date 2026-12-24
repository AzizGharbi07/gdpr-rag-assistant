from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import PiiAuditLog, QueryTrace


class AuditRepository:
    """Persistence helpers for GDPR PII redaction metadata and RAG query traces."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def record_pii_redactions(
        self,
        *,
        request_id: str,
        direction: str,
        counts_by_type: dict[str, int],
        privacy_mode: str,
        provider: str,
    ) -> list[PiiAuditLog]:
        """Persist counts per detected entity type (never raw PII values)."""
        created: list[PiiAuditLog] = []
        for entity_type, count in counts_by_type.items():
            if count <= 0:
                continue
            entry = PiiAuditLog(
                request_id=request_id,
                direction=direction,
                entity_type=entity_type,
                redaction_count=int(count),
                privacy_mode=privacy_mode,
                provider=provider,
            )
            self.session.add(entry)
            created.append(entry)

        if created:
            self.session.commit()
            for entry in created:
                self.session.refresh(entry)
        return created

    def record_query_trace(
        self,
        *,
        request_id: str,
        privacy_mode: str,
        llm_provider: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        retrieval_ms: float,
        pii_ms: float,
        llm_ms: float,
        total_ms: float,
        estimated_cost_usd: float,
        citation_count: int,
        status: str = "ok",
    ) -> QueryTrace:
        trace = QueryTrace(
            request_id=request_id,
            privacy_mode=privacy_mode,
            llm_provider=llm_provider,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            retrieval_ms=retrieval_ms,
            pii_ms=pii_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            estimated_cost_usd=estimated_cost_usd,
            citation_count=citation_count,
            status=status,
        )
        self.session.add(trace)
        self.session.commit()
        self.session.refresh(trace)
        return trace

    def list_pii_audit_logs(self, limit: int = 50) -> tuple[list[PiiAuditLog], dict[str, int]]:
        items = list(
            self.session.execute(
                select(PiiAuditLog).order_by(PiiAuditLog.created_at.desc()).limit(limit)
            ).scalars()
        )
        rows = self.session.execute(
            select(
                PiiAuditLog.entity_type,
                func.sum(PiiAuditLog.redaction_count),
            ).group_by(PiiAuditLog.entity_type)
        ).all()
        totals = {str(entity_type): int(total) for entity_type, total in rows}
        return items, totals

    def list_query_traces(self, limit: int = 50) -> list[QueryTrace]:
        return list(
            self.session.execute(
                select(QueryTrace).order_by(QueryTrace.created_at.desc()).limit(limit)
            ).scalars()
        )
