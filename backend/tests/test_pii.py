from __future__ import annotations

import pytest

from app.services.pii import PiiEntitySpan, get_pii_redactor, is_valid_iban


def test_is_valid_iban_verifies_mod97_checksum() -> None:
    assert is_valid_iban("DE89 3704 0044 0532 0130 00") is True
    assert is_valid_iban("DE89370400440532013000") is True
    assert is_valid_iban("DE00 3704 0044 0532 0130 00") is False
    assert is_valid_iban("DE89 3704 0044") is False
    assert is_valid_iban("not-an-iban") is False


@pytest.fixture(scope="module")
def redactor():
    return get_pii_redactor(score_threshold=0.5)


def test_redacts_german_pii_entities_and_hides_raw_values(redactor) -> None:
    raw_text = (
        "Ansprechpartner: Lukas Weber. Bitte informieren Sie Herr Max Mustermann und "
        "Frau Dr. Anna Schmidt unter max.mustermann@example.de, Tel +49 6151 123456 "
        "oder 0171 9876543, IBAN DE89 3704 0044 0532 0130 00, Steuer-ID: 12345678901."
    )
    result = redactor.redact(raw_text, language="de")

    for secret in (
        "Lukas Weber",
        "Max Mustermann",
        "Anna Schmidt",
        "max.mustermann@example.de",
        "+49 6151 123456",
        "0171 9876543",
        "DE89 3704 0044 0532 0130 00",
        "12345678901",
    ):
        assert secret not in result.redacted_text

    assert result.counts_by_type["DE_IBAN"] == 1
    assert result.counts_by_type["EMAIL_ADDRESS"] == 1
    assert result.counts_by_type["DE_TAX_ID"] == 1
    assert result.counts_by_type["PHONE_NUMBER"] == 2
    assert result.counts_by_type["PERSON"] == 3
    assert result.total_redactions == 8

    # Audit-safe span metadata must never expose raw PII text attributes.
    span_fields = set(PiiEntitySpan.__dataclass_fields__.keys())
    assert span_fields == {"entity_type", "start", "end", "score", "placeholder"}


def test_repeated_entity_gets_consistent_placeholder(redactor) -> None:
    text = "Mail an anna@example.de und CC an anna@example.de, aber nicht bob@example.de."
    result = redactor.redact(text, language="de")
    assert result.redacted_text.count("<EMAIL_ADDRESS_1>") == 2
    assert result.redacted_text.count("<EMAIL_ADDRESS_2>") == 1
    assert "anna@example.de" not in result.redacted_text
    assert "bob@example.de" not in result.redacted_text


def test_invalid_checksum_iban_is_not_flagged_as_de_iban(redactor) -> None:
    text = "Ungueltige Kennung DE00 3704 0044 0532 0130 00 im Testprotokoll."
    result = redactor.redact(text, language="de")
    assert result.counts_by_type.get("DE_IBAN", 0) == 0


def test_redact_rag_payload_shares_placeholders_across_query_and_chunks(redactor) -> None:
    result = redactor.redact_rag_payload(
        query="Wie lautet die IBAN von max@example.de?",
        chunk_texts=[
            "Kontakt max@example.de, IBAN DE89 3704 0044 0532 0130 00.",
            "Zweite Erwaehnung von max@example.de ohne Bankdaten.",
        ],
        language="de",
    )
    assert "<EMAIL_ADDRESS_1>" in result.redacted_query
    assert "<EMAIL_ADDRESS_1>" in result.redacted_chunks[0]
    assert "<EMAIL_ADDRESS_1>" in result.redacted_chunks[1]
    assert "<DE_IBAN_1>" in result.redacted_chunks[0]
    assert "max@example.de" not in result.redacted_query
    assert "DE89 3704 0044 0532 0130 00" not in result.redacted_chunks[0]
