from __future__ import annotations

import re

from presidio_analyzer import Pattern, PatternRecognizer

_IBAN_CLEAN_RE = re.compile(r"\s+")
_DE_IBAN_PATTERN = r"\bDE\d{2}(?:\s?\d{4}){4}\s?\d{2}\b"
_DE_PHONE_PATTERNS: list[tuple[str, str, float]] = [
    (
        "de_phone_international",
        r"(?:\+49|0049)[\s./-]?(?:\(0\)\s?)?[1-9]\d{1,4}(?:[\s./-]?\d{2,8}){1,3}\b",
        0.75,
    ),
    (
        "de_phone_mobile",
        r"\b01[5-7]\d(?:[\s./-]?\d{3,4}){1,2}\s?\d{1,4}\b",
        0.7,
    ),
    (
        "de_phone_landline",
        r"\b0[2-9]\d{1,4}[\s/-]\d{3,8}(?:-\d{1,4})?\b",
        0.6,
    ),
]
_DE_TAX_ID_PATTERN = r"\b[1-9]\d{1}\s?\d{3}\s?\d{3}\s?\d{3}\b"
_PERSON_HONORIFIC_PATTERN = (
    r"\b(?:Herr|Frau|Mr\.?|Mrs\.?|Ms\.?)\s+"
    r"(?:(?:Dr\.|Prof\.)\s+)?"
    r"[A-ZÄÖÜ][a-zäöüß-]+\s+[A-ZÄÖÜ][a-zäöüß-]+\b"
)
_PERSON_LABEL_PATTERN = (
    r"(?:(?<=Ansprechpartner:\s)|(?<=Kontakt:\s)|(?<=Sachbearbeiter:\s)"
    r"|(?<=Bearbeiter:\s)|(?<=Mitarbeiter:\s)|(?<=Name:\s)|(?<=Contact:\s))"
    r"(?:(?:Dr\.|Prof\.)\s+)?[A-ZÄÖÜ][a-zäöüß-]+\s+[A-ZÄÖÜ][a-zäöüß-]+\b"
)
_EMAIL_PATTERN = r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"


def is_valid_iban(iban: str) -> bool:
    """Validate IBAN structure and ISO 13616 MOD-97 checksum (22 chars required for DE)."""
    cleaned = _IBAN_CLEAN_RE.sub("", iban).upper()
    if len(cleaned) < 15 or len(cleaned) > 34 or not cleaned.isalnum():
        return False
    if cleaned.startswith("DE") and len(cleaned) != 22:
        return False
    if not (cleaned[:2].isalpha() and cleaned[2:4].isdigit()):
        return False

    rearranged = cleaned[4:] + cleaned[:4]
    numeric_parts = [str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged]
    return int("".join(numeric_parts)) % 97 == 1


class GermanIbanRecognizer(PatternRecognizer):
    """Detects German IBANs and verifies the ISO 13616 MOD-97 checksum."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(
            supported_entity="DE_IBAN",
            name=f"GermanIbanRecognizer_{supported_language}",
            supported_language=supported_language,
            patterns=[
                Pattern(name="de_iban", regex=_DE_IBAN_PATTERN, score=0.95),
            ],
            context=["iban", "bankverbindung", "konto", "kontonummer", "sepa", "überweisung"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        return is_valid_iban(pattern_text)


class GermanPhoneRecognizer(PatternRecognizer):
    """Detects German international, mobile, and landline phone numbers."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(
            supported_entity="PHONE_NUMBER",
            name=f"GermanPhoneRecognizer_{supported_language}",
            supported_language=supported_language,
            patterns=[
                Pattern(name=name, regex=regex, score=score)
                for name, regex, score in _DE_PHONE_PATTERNS
            ],
            context=["tel", "telefon", "mobil", "handy", "phone", "call", "fax", "nummer"],
        )


class GermanTaxIdRecognizer(PatternRecognizer):
    """Detects 11-digit German Steuer-ID numbers when supported by tax context."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(
            supported_entity="DE_TAX_ID",
            name=f"GermanTaxIdRecognizer_{supported_language}",
            supported_language=supported_language,
            patterns=[
                Pattern(name="de_tax_id", regex=_DE_TAX_ID_PATTERN, score=0.35),
            ],
            context=[
                "steuer-id",
                "steuerid",
                "steueridentifikationsnummer",
                "idnr",
                "tax id",
                "tin",
            ],
        )


class ContextualPersonRecognizer(PatternRecognizer):
    """Detects German/English honorific and label-prefixed person names without heavy NER."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(
            supported_entity="PERSON",
            name=f"ContextualPersonRecognizer_{supported_language}",
            supported_language=supported_language,
            patterns=[
                Pattern(name="honorific_person", regex=_PERSON_HONORIFIC_PATTERN, score=0.85),
                Pattern(name="label_person", regex=_PERSON_LABEL_PATTERN, score=0.85),
            ],
            context=["name", "ansprechpartner", "kontakt", "mitarbeiter", "kunde", "herr", "frau"],
        )


class StrictEmailRecognizer(PatternRecognizer):
    """Detects emails including private/RFC-2606 TLDs (.example, .internal, .local)."""

    def __init__(self, supported_language: str = "de") -> None:
        super().__init__(
            supported_entity="EMAIL_ADDRESS",
            name=f"StrictEmailRecognizer_{supported_language}",
            supported_language=supported_language,
            patterns=[
                Pattern(name="email_rfc", regex=_EMAIL_PATTERN, score=0.85),
            ],
            context=["email", "e-mail", "mail", "kontakt", "contact"],
        )


def build_german_recognizers(language: str) -> list[PatternRecognizer]:
    """Instantiate all custom German/EU compliance recognizers for a language."""
    return [
        GermanIbanRecognizer(supported_language=language),
        GermanPhoneRecognizer(supported_language=language),
        GermanTaxIdRecognizer(supported_language=language),
        ContextualPersonRecognizer(supported_language=language),
        StrictEmailRecognizer(supported_language=language),
    ]
