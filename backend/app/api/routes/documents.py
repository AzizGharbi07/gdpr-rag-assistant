from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse

from app.api.dependencies import get_app_settings, get_document_repository, get_ingestion_service
from app.core.config import Settings
from app.schemas.documents import (
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
)
from app.services.documents import DocumentRepository
from app.services.embeddings import EmbeddingError
from app.services.ingestion import (
    DocumentTooLargeError,
    EmptyDocumentError,
    IngestionService,
    UnsupportedFileTypeError,
)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_200_OK: {"model": DocumentUploadResponse},
        status.HTTP_400_BAD_REQUEST: {"description": "Empty or unreadable document"},
        status.HTTP_413_CONTENT_TOO_LARGE: {"description": "File exceeds size limit"},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"description": "Unsupported file type"},
        status.HTTP_502_BAD_GATEWAY: {"description": "Embedding provider error"},
    },
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    ingestion_service: Annotated[IngestionService, Depends(get_ingestion_service)],
    language: Annotated[str, Form(min_length=2, max_length=16)] = "de",
    force_reindex: Annotated[bool, Form()] = False,
) -> DocumentUploadResponse | JSONResponse:
    """Ingest a PDF, Markdown, or plain-text document idempotently by SHA-256 hash."""
    raw = await file.read(settings.max_upload_bytes + 1)
    filename = file.filename or "upload.txt"

    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File '{filename}' exceeds max size of {settings.max_upload_bytes} bytes.",
        )

    try:
        result = ingestion_service.ingest_bytes(
            filename=filename,
            content=raw,
            content_type=file.content_type,
            language=language,
            force_reindex=force_reindex,
        )
    except DocumentTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    payload = DocumentUploadResponse(
        document_id=result.document_id,
        filename=result.filename,
        content_type=result.content_type,
        sha256_hash=result.sha256_hash,
        language=result.language,
        chunk_count=result.chunk_count,
        status=result.status,
        deduplicated=result.deduplicated,
    )
    if result.deduplicated:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=payload.model_dump(mode="json"),
        )
    return payload


@router.get("", response_model=DocumentListResponse, status_code=status.HTTP_200_OK)
def list_documents(
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """List ingested documents with pagination."""
    items, total = repo.list_documents(limit=limit, offset=offset)
    return DocumentListResponse(
        items=[DocumentSummary.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentSummary, status_code=status.HTTP_200_OK)
def get_document(
    document_id: uuid.UUID,
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> DocumentSummary:
    """Retrieve metadata for a single document."""
    doc = repo.get_document(document_id)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentSummary.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: uuid.UUID,
    repo: Annotated[DocumentRepository, Depends(get_document_repository)],
) -> Response:
    """Delete a document and cascade-delete all associated chunks."""
    deleted = repo.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
