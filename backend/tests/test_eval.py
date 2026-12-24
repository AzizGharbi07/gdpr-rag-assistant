from __future__ import annotations

import json
from pathlib import Path

from eval.eval import run_offline_evaluation
from eval.metrics import (
    citation_faithfulness,
    count_pii_leaks,
    keyword_coverage,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_retrieval_metrics() -> None:
    retrieved = ["a.md", "b.md", "c.md"]
    assert precision_at_k(retrieved, ["b.md"], 2) == 0.5
    assert recall_at_k(retrieved, ["b.md", "d.md"], 3) == 0.5
    assert reciprocal_rank(retrieved, ["c.md"]) == 1.0 / 3.0
    assert reciprocal_rank(retrieved, ["missing.md"]) == 0.0


def test_keyword_coverage_and_faithfulness_and_pii_leaks() -> None:
    assert keyword_coverage("Die Frist betraegt 10 Jahre.", ["10 Jahre", "Frist"]) == 1.0
    assert keyword_coverage("Unbekannt", ["10 Jahre", "Frist"]) == 0.0

    score = citation_faithfulness(
        "Buchungsbelege werden 10 Jahre archiviert [1].",
        ["Buchungsbelege werden 10 Jahre unveraendert archiviert."],
        answerable=True,
    )
    assert score >= 0.9

    abstain_score = citation_faithfulness(
        "Based on the provided documents, there is insufficient information.",
        [],
        answerable=False,
    )
    assert abstain_score == 1.0

    assert count_pii_leaks(["Safe <DE_IBAN_1>"], ["DE89 3704 0044 0532 0130 00"]) == []
    assert count_pii_leaks(
        ["Oops DE89 3704 0044 0532 0130 00"],
        ["DE89 3704 0044 0532 0130 00"],
    ) == ["DE89 3704 0044 0532 0130 00"]


def test_eval_dataset_references_existing_corpus_files() -> None:
    dataset_path = REPO_ROOT / "eval" / "dataset.json"
    docs_dir = REPO_ROOT / "data" / "sample_docs"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(dataset) >= 10
    existing_docs = {p.name for p in docs_dir.glob("*.md")}
    for case in dataset:
        for expected in case["expected_documents"]:
            assert expected in existing_docs, f"Missing corpus file: {expected}"


def test_offline_evaluation_passes_quality_and_privacy_gates() -> None:
    report = run_offline_evaluation(top_k=3)
    assert report.egress_pii_leaks == 0
    assert report.total_pii_redacted > 0
    assert report.retrieval["hybrid"].mrr >= 0.7
    assert report.retrieval["hybrid"].recall_at_k >= 0.8
    assert report.mean_faithfulness >= 0.7
