from __future__ import annotations

import pytest

from app.services.ingestion import (
    EmptyDocumentError,
    ParsedSection,
    UnsupportedFileTypeError,
    chunk_sections,
    parse_document,
    sanitize_text,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing the provided ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(buf)


def test_sanitize_text_strips_nul_and_normalizes_newlines() -> None:
    raw = "Line 1\x00\r\n\r\n\r\n\r\nLine 2\rLine 3   "
    assert sanitize_text(raw) == "Line 1\n\nLine 2\nLine 3"


def test_parse_markdown_extracts_section_headings() -> None:
    content = (
        b"# Datenschutzrichtlinie\n\n"
        b"Allgemeine Hinweise zur Verarbeitung.\n\n"
        b"## Aufbewahrungsfristen\n\n"
        b"Belege werden 10 Jahre gespeichert.\n\n"
        b"### Ausnahmen\n\n"
        b"Gesetzliche Pflichten bleiben unberuehrt.\n"
    )

    parsed = parse_document("policy.md", content)
    assert parsed.content_type == "text/markdown"
    assert [s.section_title for s in parsed.sections] == [
        "Datenschutzrichtlinie",
        "Aufbewahrungsfristen",
        "Ausnahmen",
    ]
    assert "10 Jahre" in parsed.sections[1].text


def test_parse_plain_text_and_pdf() -> None:
    txt = parse_document("notes.txt", b"Hello GDPR world.")
    assert txt.content_type == "text/plain"
    assert len(txt.sections) == 1
    assert txt.sections[0].page_number is None

    pdf_bytes = _build_minimal_pdf("GDPR Compliance Manual Page One")
    pdf = parse_document("manual.pdf", pdf_bytes)
    assert pdf.content_type == "application/pdf"
    assert len(pdf.sections) == 1
    assert pdf.sections[0].page_number == 1
    assert "GDPR Compliance Manual" in pdf.sections[0].text


def test_parse_rejects_unsupported_and_empty_documents() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        parse_document("malware.exe", b"MZ\x90\x00", content_type="application/octet-stream")

    with pytest.raises(EmptyDocumentError):
        parse_document("empty.txt", b"   \n\n\x00  ")


def test_chunk_sections_preserves_metadata_overlap_and_indices() -> None:
    para1 = "Datenschutz ist ein zentrales Prinzip fuer Unternehmens-KI in Deutschland."
    para2 = "Alle personenbezogenen Daten muessen vor externen API-Aufrufen maskiert werden."
    para3 = "Alternativ kann das System vollstaendig lokal mit Ollama betrieben werden."
    sections = [
        ParsedSection(
            text=f"{para1}\n\n{para2}\n\n{para3}",
            page_number=2,
            section_title="Sicherheit",
        ),
        ParsedSection(
            text="Zusatzhinweis fuer das Betriebsteam.",
            page_number=3,
            section_title="Betrieb",
        ),
    ]

    drafts = chunk_sections(sections, chunk_size_chars=120, chunk_overlap_chars=30)
    assert len(drafts) >= 3
    assert [d.chunk_index for d in drafts] == list(range(len(drafts)))
    assert drafts[0].page_number == 2
    assert drafts[0].section_title == "Sicherheit"
    assert drafts[-1].page_number == 3
    assert drafts[-1].section_title == "Betrieb"
    assert all(d.token_count >= 1 for d in drafts)


def test_chunk_sections_validates_overlap_bounds() -> None:
    sections = [ParsedSection(text="Sample text")]
    with pytest.raises(ValueError, match="chunk_overlap_chars"):
        chunk_sections(sections, chunk_size_chars=100, chunk_overlap_chars=100)
    with pytest.raises(ValueError, match="chunk_size_chars"):
        chunk_sections(sections, chunk_size_chars=0, chunk_overlap_chars=0)
