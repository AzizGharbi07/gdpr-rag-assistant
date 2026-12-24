from __future__ import annotations

import re
from collections.abc import Sequence

_CITATION_RE = re.compile(r"\[(\d+)\]")
_WORD_RE = re.compile(r"[a-zA-ZäöüßÄÖÜ0-9]+")
_ABSTENTION_PHRASES: tuple[str, ...] = (
    "insufficient information",
    "not enough information",
    "do not contain enough information",
    "nicht ausreichend",
    "keine informationen",
    "nicht beantworten",
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "based",
        "retrieved",
        "policy",
        "documents",
        "additional",
        "supporting",
        "context",
        "available",
        "der",
        "die",
        "das",
        "und",
        "oder",
        "fuer",
        "mit",
        "von",
        "bei",
        "ist",
        "sind",
        "wird",
        "werden",
        "eine",
        "einen",
        "einem",
        "einer",
        "nach",
        "auch",
        "auf",
        "zum",
        "zur",
    }
)


def precision_at_k(
    retrieved_docs: Sequence[str],
    expected_docs: Sequence[str],
    k: int,
) -> float:
    """Fraction of top-k retrieved documents that are relevant."""
    if k <= 0 or not expected_docs:
        return 0.0
    top = list(retrieved_docs)[:k]
    if not top:
        return 0.0
    expected = set(expected_docs)
    hits = sum(1 for doc in top if doc in expected)
    return hits / len(top)


def recall_at_k(
    retrieved_docs: Sequence[str],
    expected_docs: Sequence[str],
    k: int,
) -> float:
    """Fraction of unique expected documents retrieved in top-k."""
    if k <= 0 or not expected_docs:
        return 0.0
    top = set(list(retrieved_docs)[:k])
    expected = set(expected_docs)
    return len(top & expected) / len(expected)


def reciprocal_rank(
    retrieved_docs: Sequence[str],
    expected_docs: Sequence[str],
) -> float:
    """Reciprocal rank (1 / rank) of the first relevant retrieved document."""
    if not expected_docs:
        return 0.0
    expected = set(expected_docs)
    for idx, doc in enumerate(retrieved_docs, start=1):
        if doc in expected:
            return 1.0 / idx
    return 0.0


def keyword_coverage(answer: str, expected_keywords: Sequence[str]) -> float:
    """Fraction of expected domain keywords present (case-insensitive) in the answer."""
    if not expected_keywords:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return hits / len(expected_keywords)


def citation_faithfulness(
    answer: str,
    context_passages: Sequence[str],
    *,
    answerable: bool,
) -> float:
    """Measure answer grounding via citation validity + context lexical overlap (or abstention)."""
    lowered = answer.lower()
    if not answerable:
        abstained = any(phrase in lowered for phrase in _ABSTENTION_PHRASES)
        return 1.0 if abstained else 0.0

    if not answer.strip() or not context_passages:
        return 0.0

    cited_indices = [int(match) for match in _CITATION_RE.findall(answer)]
    if not cited_indices:
        citation_score = 0.0
    else:
        valid_count = sum(1 for idx in cited_indices if 1 <= idx <= len(context_passages))
        citation_score = valid_count / len(cited_indices)

    context_tokens = {
        tok.lower()
        for passage in context_passages
        for tok in _WORD_RE.findall(passage)
        if len(tok) >= 3 and tok.lower() not in _STOPWORDS
    }
    answer_tokens = [
        tok.lower()
        for tok in _WORD_RE.findall(_CITATION_RE.sub("", answer))
        if len(tok) >= 3 and tok.lower() not in _STOPWORDS
    ]
    if not answer_tokens:
        grounding_score = 0.0
    else:
        supported = sum(1 for tok in answer_tokens if tok in context_tokens)
        grounding_score = supported / len(answer_tokens)

    return round(0.5 * citation_score + 0.5 * grounding_score, 4)


def count_pii_leaks(texts: Sequence[str], forbidden_pii: Sequence[str]) -> list[str]:
    """Return any forbidden raw PII strings found (case-insensitive) across texts."""
    if not forbidden_pii:
        return []
    combined = "\n".join(texts).lower()
    return [secret for secret in forbidden_pii if secret.lower() in combined]
