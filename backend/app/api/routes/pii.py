from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_app_pii_redactor
from app.schemas.pii import PiiEntitySpanSchema, PiiRedactRequest, PiiRedactResponse
from app.services.pii import PiiRedactor

router = APIRouter(prefix="/api/v1/pii", tags=["pii"])


@router.post("/redact", response_model=PiiRedactResponse, status_code=status.HTTP_200_OK)
def redact_text(
    payload: PiiRedactRequest,
    pii_redactor: Annotated[PiiRedactor, Depends(get_app_pii_redactor)],
) -> PiiRedactResponse:
    """Detect and redact PII entities in preview mode without persisting input text."""
    result = pii_redactor.redact(payload.text, language=payload.language)
    return PiiRedactResponse(
        redacted_text=result.redacted_text,
        entities=[
            PiiEntitySpanSchema(
                entity_type=span.entity_type,
                start=span.start,
                end=span.end,
                score=span.score,
                placeholder=span.placeholder,
            )
            for span in result.entities
        ],
        counts_by_type=result.counts_by_type,
        total_redactions=result.total_redactions,
        duration_ms=result.duration_ms,
        engine_mode=result.engine_mode,
    )
