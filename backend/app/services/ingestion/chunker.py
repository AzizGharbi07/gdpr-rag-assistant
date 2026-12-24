from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.services.ingestion.parsers import ParsedSection

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class ChunkDraft:
    """Prepared chunk ready to be embedded and persisted."""

    chunk_index: int
    content: str
    page_number: int | None
    section_title: str | None
    token_count: int


def estimate_token_count(text: str) -> int:
    """Deterministic whitespace token count estimate."""
    words = text.split()
    return max(1, len(words))


def _hard_split(text: str, max_chars: int) -> list[str]:
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _split_oversized_unit(text: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph into sentence, word, or hard character slices."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]
    if len(sentences) <= 1:
        words = text.split()
        current = ""
        for word in words:
            if len(word) > max_chars:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(_hard_split(word, max_chars))
            elif not current:
                current = word
            elif len(current) + 1 + len(word) <= max_chars:
                current = f"{current} {word}"
            else:
                pieces.append(current)
                current = word
        if current:
            pieces.append(current)
        return pieces

    for sentence in sentences:
        if len(sentence) <= max_chars:
            pieces.append(sentence)
        else:
            pieces.extend(_split_oversized_unit(sentence, max_chars))
    return pieces


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Extract up to overlap_chars from the end of text, preferring word boundaries."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:]
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx + 1 < len(snippet):
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def _split_section_text(text: str, chunk_size_chars: int, chunk_overlap_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        units.extend(_split_oversized_unit(paragraph, chunk_size_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue

        candidate = f"{current}\n\n{unit}"
        if len(candidate) <= chunk_size_chars:
            current = candidate
            continue

        chunks.append(current)
        overlap = _tail_overlap(current, chunk_overlap_chars)
        if overlap and len(overlap) + 1 + len(unit) <= chunk_size_chars:
            current = f"{overlap} {unit}"
        else:
            current = unit

    if current:
        chunks.append(current)
    return chunks


def chunk_sections(
    sections: Sequence[ParsedSection],
    *,
    chunk_size_chars: int = 1000,
    chunk_overlap_chars: int = 150,
) -> list[ChunkDraft]:
    """Chunk parsed sections with overlap while preserving page and heading metadata."""
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be greater than 0.")
    if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must satisfy 0 <= overlap < chunk_size_chars.")

    drafts: list[ChunkDraft] = []
    next_index = 0
    for section in sections:
        parts = _split_section_text(section.text, chunk_size_chars, chunk_overlap_chars)
        for part in parts:
            cleaned = part.strip()
            if not cleaned:
                continue
            drafts.append(
                ChunkDraft(
                    chunk_index=next_index,
                    content=cleaned,
                    page_number=section.page_number,
                    section_title=section.section_title,
                    token_count=estimate_token_count(cleaned),
                )
            )
            next_index += 1
    return drafts
