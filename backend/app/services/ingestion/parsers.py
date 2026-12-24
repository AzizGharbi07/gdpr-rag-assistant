from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.services.ingestion.exceptions import EmptyDocumentError, UnsupportedFileTypeError

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")

_SUPPORTED_CONTENT_TYPES: dict[str, str] = {
    "application/pdf": "pdf",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/plain": "text",
}

_EXTENSION_TO_KIND: dict[str, tuple[str, str]] = {
    ".pdf": ("pdf", "application/pdf"),
    ".md": ("markdown", "text/markdown"),
    ".markdown": ("markdown", "text/markdown"),
    ".txt": ("text", "text/plain"),
}


@dataclass(frozen=True)
class ParsedSection:
    """Extracted logical section preserving optional page and heading metadata."""

    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized representation of a parsed input document."""

    filename: str
    content_type: str
    sections: list[ParsedSection]


def sanitize_text(text: str) -> str:
    """Strip NUL bytes, normalize line endings, and collapse excessive blank lines."""
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _EXCESS_BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _detect_format(filename: str, content_type: str | None) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    if suffix in _EXTENSION_TO_KIND:
        return _EXTENSION_TO_KIND[suffix]

    normalized_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_ct in _SUPPORTED_CONTENT_TYPES:
        return _SUPPORTED_CONTENT_TYPES[normalized_ct], normalized_ct

    raise UnsupportedFileTypeError(
        f"Unsupported file format for '{filename}' (content_type={content_type!r}). "
        "Allowed formats: .pdf, .md, .markdown, .txt."
    )


def _parse_pdf(filename: str, content: bytes) -> list[ParsedSection]:
    try:
        reader = PdfReader(io.BytesIO(content))
    except PdfReadError as exc:
        raise EmptyDocumentError(f"Could not read PDF '{filename}': {exc}") from exc

    sections: list[ParsedSection] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = sanitize_text(raw_text)
        if cleaned:
            sections.append(ParsedSection(text=cleaned, page_number=page_idx, section_title=None))
    return sections


def _parse_markdown(text: str) -> list[ParsedSection]:
    normalized = sanitize_text(text)
    if not normalized:
        return []

    sections: list[ParsedSection] = []
    current_title: str | None = None
    buffer: list[str] = []

    def flush_buffer() -> None:
        body = sanitize_text("\n".join(buffer))
        if body:
            sections.append(ParsedSection(text=body, page_number=None, section_title=current_title))
        buffer.clear()

    for line in normalized.split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            flush_buffer()
            current_title = match.group(2).strip()
        else:
            buffer.append(line)

    flush_buffer()
    return sections


def _decode_text(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1", errors="replace")


def parse_document(
    filename: str,
    content: bytes,
    content_type: str | None = None,
) -> ParsedDocument:
    """Parse PDF, Markdown, or plain-text bytes into structured non-empty sections."""
    kind, resolved_content_type = _detect_format(filename, content_type)

    if kind == "pdf":
        sections = _parse_pdf(filename, content)
    elif kind == "markdown":
        sections = _parse_markdown(_decode_text(content))
    else:
        cleaned = sanitize_text(_decode_text(content))
        sections = [ParsedSection(text=cleaned)] if cleaned else []

    if not sections:
        raise EmptyDocumentError(f"Document '{filename}' contains no extractable text.")

    return ParsedDocument(
        filename=filename,
        content_type=resolved_content_type,
        sections=sections,
    )
