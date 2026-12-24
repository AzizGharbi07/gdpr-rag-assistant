from __future__ import annotations

import uuid
from unittest.mock import MagicMock

from app.core.config import Settings
from app.services.embeddings import MockEmbeddingClient
from app.services.retrieval import HybridRetriever, RankedCandidate, reciprocal_rank_fusion


def _candidate(
    chunk_id: uuid.UUID,
    rank: int,
    score: float,
    chunk_index: int = 0,
    filename: str = "policy.md",
) -> RankedCandidate:
    return RankedCandidate(
        chunk_id=chunk_id,
        document_id=uuid.uuid4(),
        filename=filename,
        chunk_index=chunk_index,
        page_number=1,
        section_title="Section",
        content=f"content-{chunk_index}",
        score=score,
        rank=rank,
    )


def test_rrf_ranks_hybrid_overlap_above_single_modality_hits() -> None:
    id_both = uuid.uuid4()
    id_vec_only = uuid.uuid4()
    id_lex_only = uuid.uuid4()

    vector_hits = [
        _candidate(id_vec_only, rank=1, score=0.92, chunk_index=0),
        _candidate(id_both, rank=2, score=0.88, chunk_index=1),
    ]
    lexical_hits = [
        _candidate(id_lex_only, rank=1, score=0.75, chunk_index=2),
        _candidate(id_both, rank=2, score=0.71, chunk_index=1),
    ]

    results = reciprocal_rank_fusion(vector_hits, lexical_hits, k=60, top_k=3)
    assert len(results) == 3
    assert results[0].chunk_id == id_both
    assert results[0].matched_by == "hybrid"
    assert results[0].vector_rank == 2
    assert results[0].lexical_rank == 2

    by_id = {item.chunk_id: item for item in results}
    assert by_id[id_vec_only].matched_by == "vector"
    assert by_id[id_lex_only].matched_by == "lexical"


def test_rrf_handles_empty_inputs_and_respects_top_k() -> None:
    assert reciprocal_rank_fusion([], [], top_k=5) == []
    hits = [_candidate(uuid.uuid4(), rank=i, score=1.0 / i, chunk_index=i) for i in range(1, 5)]
    limited = reciprocal_rank_fusion(hits, [], top_k=2)
    assert len(limited) == 2


def test_hybrid_retriever_dispatches_expected_modalities() -> None:
    settings = Settings(_env_file=None, llm_provider="mock", embedding_provider="mock")
    retriever = HybridRetriever(
        session=MagicMock(),
        embedding_client=MockEmbeddingClient(dimension=768),
        settings=settings,
    )

    c_vec = _candidate(uuid.uuid4(), rank=1, score=0.9)
    c_lex = _candidate(uuid.uuid4(), rank=1, score=0.8)
    retriever._search_vector = MagicMock(return_value=[c_vec])  # type: ignore[method-assign]
    retriever._search_lexical = MagicMock(return_value=[c_lex])  # type: ignore[method-assign]

    res_hybrid = retriever.search("gdpr", mode="hybrid", top_k=5)
    assert res_hybrid.mode == "hybrid"
    assert len(res_hybrid.results) == 2
    assert retriever._search_vector.call_count == 1
    assert retriever._search_lexical.call_count == 1

    retriever._search_vector.reset_mock()
    retriever._search_lexical.reset_mock()
    res_vec = retriever.search("gdpr", mode="vector", top_k=5)
    assert [r.matched_by for r in res_vec.results] == ["vector"]
    assert retriever._search_vector.call_count == 1
    assert retriever._search_lexical.call_count == 0

    retriever._search_vector.reset_mock()
    retriever._search_lexical.reset_mock()
    res_lex = retriever.search("gdpr", mode="lexical", top_k=5)
    assert [r.matched_by for r in res_lex.results] == ["lexical"]
    assert retriever._search_vector.call_count == 0
    assert retriever._search_lexical.call_count == 1
