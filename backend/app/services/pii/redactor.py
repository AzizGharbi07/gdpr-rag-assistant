from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import spacy
from presidio_analyzer import (
    AnalyzerEngine,
    RecognizerRegistry,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine, SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    EmailRecognizer,
    IbanRecognizer,
    IpRecognizer,
    PhoneRecognizer,
)
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from presidio_anonymizer.entities import RecognizerResult as AnonRecognizerResult
from spacy.language import Language

from app.services.pii.recognizers import build_german_recognizers

SUPPORTED_LANGUAGES: tuple[str, ...] = ("de", "en")
EngineMode = Literal["spacy_ner", "presidio_rules_blank_nlp"]

_ENTITY_PRIORITY: dict[str, int] = {
    "DE_IBAN": 100,
    "IBAN_CODE": 90,
    "CREDIT_CARD": 85,
    "EMAIL_ADDRESS": 80,
    "DE_TAX_ID": 75,
    "PHONE_NUMBER": 70,
    "IP_ADDRESS": 60,
    "PERSON": 50,
}

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PiiEntitySpan:
    """Audit-safe span metadata. Intentionally excludes the raw PII text value."""

    entity_type: str
    start: int
    end: int
    score: float
    placeholder: str


@dataclass(frozen=True)
class RedactionResult:
    """Result of redacting a single text string."""

    redacted_text: str
    entities: list[PiiEntitySpan]
    counts_by_type: dict[str, int]
    total_redactions: int
    duration_ms: float
    engine_mode: EngineMode


@dataclass(frozen=True)
class RagRedactionResult:
    """Result of redacting a query and retrieved chunks with shared placeholders."""

    redacted_query: str
    redacted_chunks: list[str]
    entities: list[PiiEntitySpan]
    counts_by_type: dict[str, int]
    total_redactions: int
    duration_ms: float
    engine_mode: EngineMode


class BlankSpacyNlpEngine(NlpEngine):
    """Lightweight spaCy blank tokenizer adapter for Presidio when NER models are absent."""

    def __init__(self, languages: Sequence[str] = SUPPORTED_LANGUAGES) -> None:
        self._languages = list(languages)
        self._models: dict[str, Language] = {}

    def load(self) -> None:
        for lang in self._languages:
            if lang not in self._models:
                self._models[lang] = spacy.blank(lang)

    def is_loaded(self) -> bool:
        return bool(self._models) and all(lang in self._models for lang in self._languages)

    def _get_model(self, language: str) -> Language:
        if not self.is_loaded():
            self.load()
        return self._models.get(language) or self._models[self._languages[0]]

    def process_text(self, text: str, language: str) -> NlpArtifacts:
        nlp = self._get_model(language)
        doc = nlp(text)
        tokens_indices = [token.idx for token in doc]
        # Blank spaCy models do not populate lemma_; lowercase text preserves context matching.
        lemmas = [token.lemma_ or token.text.lower() for token in doc]
        return NlpArtifacts(
            entities=[],
            tokens=doc,
            tokens_indices=tokens_indices,
            lemmas=lemmas,
            nlp_engine=self,
            language=language,
        )

    def process_batch(
        self,
        texts: Iterable[str],
        language: str,
        batch_size: int = 1,
        n_process: int = 1,
        **kwargs: Any,
    ) -> Iterator[tuple[str, NlpArtifacts]]:
        for text in texts:
            yield text, self.process_text(text, language)

    def is_stopword(self, word: str, language: str) -> bool:
        nlp = self._get_model(language)
        return bool(nlp.vocab[word].is_stop)

    def is_punct(self, word: str, language: str) -> bool:
        nlp = self._get_model(language)
        return bool(nlp.vocab[word].is_punct)

    def get_supported_entities(self) -> list[str]:
        return []

    def get_supported_languages(self) -> list[str]:
        return list(self._languages)


def _resolve_nlp_engine() -> tuple[NlpEngine, EngineMode]:
    has_de = spacy.util.is_package("de_core_news_sm")
    has_en = spacy.util.is_package("en_core_web_sm")
    if has_de and has_en:
        engine = SpacyNlpEngine(
            models=[
                {"lang_code": "de", "model_name": "de_core_news_sm"},
                {"lang_code": "en", "model_name": "en_core_web_sm"},
            ]
        )
        engine.load()
        return engine, "spacy_ner"

    blank_engine = BlankSpacyNlpEngine(languages=SUPPORTED_LANGUAGES)
    blank_engine.load()
    return blank_engine, "presidio_rules_blank_nlp"


def _build_registry() -> RecognizerRegistry:
    registry = RecognizerRegistry(supported_languages=list(SUPPORTED_LANGUAGES))
    for lang in SUPPORTED_LANGUAGES:
        registry.add_recognizer(EmailRecognizer(supported_language=lang))
        registry.add_recognizer(CreditCardRecognizer(supported_language=lang))
        registry.add_recognizer(IpRecognizer(supported_language=lang))
        registry.add_recognizer(IbanRecognizer(supported_language=lang))
        registry.add_recognizer(PhoneRecognizer(supported_language=lang))
        for recognizer in build_german_recognizers(lang):
            registry.add_recognizer(recognizer)
    return registry


def _resolve_overlaps(results: list[RecognizerResult]) -> list[RecognizerResult]:
    """Keep highest-priority, highest-score non-overlapping spans sorted left to right."""
    ranked = sorted(
        results,
        key=lambda r: (
            _ENTITY_PRIORITY.get(r.entity_type, 10),
            r.score,
            r.end - r.start,
        ),
        reverse=True,
    )

    kept: list[RecognizerResult] = []
    for candidate in ranked:
        if any(
            not (candidate.end <= existing.start or candidate.start >= existing.end)
            for existing in kept
        ):
            continue
        kept.append(candidate)

    kept.sort(key=lambda r: r.start)
    return kept


def _normalize_match_value(entity_type: str, value: str) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", value.strip()).lower()
    if entity_type in {"DE_IBAN", "IBAN_CODE", "PHONE_NUMBER", "DE_TAX_ID"}:
        return re.sub(r"[\s./()-]+", "", collapsed)
    return collapsed


class PiiRedactor:
    """GDPR PII detector and anonymizer built on Microsoft Presidio."""

    def __init__(self, score_threshold: float = 0.5) -> None:
        self.score_threshold = score_threshold
        nlp_engine, engine_mode = _resolve_nlp_engine()
        self.engine_mode: EngineMode = engine_mode
        registry = _build_registry()
        self._analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=list(SUPPORTED_LANGUAGES),
        )
        self._anonymizer = AnonymizerEngine()

    def _normalize_language(self, language: str) -> str:
        return language if language in SUPPORTED_LANGUAGES else "de"

    def _redact_with_shared_map(
        self,
        text: str,
        language: str,
        placeholder_map: dict[tuple[str, str], str],
        counters: dict[str, int],
    ) -> tuple[str, list[PiiEntitySpan]]:
        if not text:
            return text, []

        lang = self._normalize_language(language)
        raw_results = self._analyzer.analyze(
            text=text,
            language=lang,
            score_threshold=self.score_threshold,
        )
        resolved = _resolve_overlaps(raw_results)
        if not resolved:
            return text, []

        spans: list[PiiEntitySpan] = []
        anon_results: list[AnonRecognizerResult] = []
        operators: dict[str, OperatorConfig] = {}

        for idx, match in enumerate(resolved):
            raw_value = text[match.start : match.end]
            norm_key = (match.entity_type, _normalize_match_value(match.entity_type, raw_value))
            placeholder = placeholder_map.get(norm_key)
            if placeholder is None:
                next_num = counters.get(match.entity_type, 0) + 1
                counters[match.entity_type] = next_num
                placeholder = f"<{match.entity_type}_{next_num}>"
                placeholder_map[norm_key] = placeholder

            slot_key = f"{match.entity_type}__{idx}"
            anon_results.append(
                AnonRecognizerResult(
                    entity_type=slot_key,
                    start=match.start,
                    end=match.end,
                    score=match.score,
                )
            )
            operators[slot_key] = OperatorConfig("replace", {"new_value": placeholder})
            spans.append(
                PiiEntitySpan(
                    entity_type=match.entity_type,
                    start=match.start,
                    end=match.end,
                    score=round(float(match.score), 4),
                    placeholder=placeholder,
                )
            )

        anonymized = self._anonymizer.anonymize(
            text=text,
            analyzer_results=anon_results,
            operators=operators,
        )
        return anonymized.text, spans

    def redact(self, text: str, language: str = "de") -> RedactionResult:
        """Detect and replace PII in a single string with deterministic indexed placeholders."""
        start = time.perf_counter()
        placeholder_map: dict[tuple[str, str], str] = {}
        counters: dict[str, int] = {}

        redacted_text, spans = self._redact_with_shared_map(
            text=text,
            language=language,
            placeholder_map=placeholder_map,
            counters=counters,
        )
        counts = dict(Counter(span.entity_type for span in spans))
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        return RedactionResult(
            redacted_text=redacted_text,
            entities=spans,
            counts_by_type=counts,
            total_redactions=len(spans),
            duration_ms=duration_ms,
            engine_mode=self.engine_mode,
        )

    def redact_rag_payload(
        self,
        query: str,
        chunk_texts: Sequence[str],
        language: str = "de",
    ) -> RagRedactionResult:
        """Redact query and retrieved chunks sharing consistent placeholders across the prompt."""
        start = time.perf_counter()
        placeholder_map: dict[tuple[str, str], str] = {}
        counters: dict[str, int] = {}
        all_spans: list[PiiEntitySpan] = []

        redacted_query, query_spans = self._redact_with_shared_map(
            text=query,
            language=language,
            placeholder_map=placeholder_map,
            counters=counters,
        )
        all_spans.extend(query_spans)

        redacted_chunks: list[str] = []
        for chunk_text in chunk_texts:
            redacted_chunk, chunk_spans = self._redact_with_shared_map(
                text=chunk_text,
                language=language,
                placeholder_map=placeholder_map,
                counters=counters,
            )
            redacted_chunks.append(redacted_chunk)
            all_spans.extend(chunk_spans)

        counts = dict(Counter(span.entity_type for span in all_spans))
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        return RagRedactionResult(
            redacted_query=redacted_query,
            redacted_chunks=redacted_chunks,
            entities=all_spans,
            counts_by_type=counts,
            total_redactions=len(all_spans),
            duration_ms=duration_ms,
            engine_mode=self.engine_mode,
        )


@lru_cache
def get_pii_redactor(score_threshold: float = 0.5) -> PiiRedactor:
    """Return a cached PiiRedactor instance for the given confidence threshold."""
    return PiiRedactor(score_threshold=score_threshold)
