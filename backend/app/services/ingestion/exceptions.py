class IngestionError(Exception):
    """Base error for document ingestion failures."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when an uploaded file format is not supported."""


class EmptyDocumentError(IngestionError):
    """Raised when a document contains no extractable text content."""


class DocumentTooLargeError(IngestionError):
    """Raised when an uploaded file exceeds the configured maximum size."""
