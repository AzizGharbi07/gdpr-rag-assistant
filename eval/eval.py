from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings  # noqa: E402
from app.services.embeddings import MockEmbeddingClient  # noqa: E402
from app.services.ingestion import chunk_sections, parse_document  # noqa: E402
from app.services.llm import LlmChunk, LlmMessage, LlmUsage, MockLlmClient  # noqa: E402
from app.services.pii import get_pii_redactor  # noqa: E402
from app.services.rag import RagService  # noqa: E402
from app.services.retrieval import (  # noqa: E402
    HybridRetriever,
    RankedCandidate,
    RetrievalMode,
    RetrievalResponse,
    reciprocal_rank_fusion,
)
from eval.metrics import (  # noqa: E402
    citation_faithfulness,
    count_pii_leaks,
    keyword_coverage,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

_TOKEN_RE = re.compile(r"[a-zA-ZäöüßÄÖÜ0-9]+")


@dataclass(frozen=True)
class RetrievalBenchmark:
    mode: str
    precision_at_k: float
    recall_at_k: float
    mrr: float


@dataclass(frozen=True)
class EvaluationReport:
    mode: str
    top_k: int
    total_cases: int
    answerable_cases: int
    retrieval: dict[str, RetrievalBenchmark]
    mean_faithfulness: float
    mean_keyword_coverage: float
    total_pii_redacted: int
    egress_pii_leaks: int
    leaked_items: list[dict[str, Any]]


@dataclass(frozen=True)
class _IndexedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    embedding: list[float]
    tokens: list[str]


class _NoOpAuditRepo:
    def record_pii_redactions(self, **_kwargs: Any) -> list[Any]:
        return []

    def record_query_trace(self, **_kwargs: Any) -> Any:
        return None


class _SpyMockLlmClient:
    def __init__(self) -> None:
        self._inner = MockLlmClient()
        self.provider = "openai"  # Simulate external egress so GDPR redaction is strictly verified.
        self.model_name = "mock-gdpr-eval"
        self.last_messages: list[LlmMessage] = []

    async def stream_chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[LlmChunk]:
        self.last_messages = list(messages)
        async for chunk in self._inner.stream_chat(messages, temperature=temperature):
            yield chunk

    async def chat(
        self,
        messages: Sequence[LlmMessage],
        *,
        temperature: float = 0.1,
    ) -> tuple[str, LlmUsage]:
        self.last_messages = list(messages)
        return await self._inner.chat(messages, temperature=temperature)


class _InMemoryHybridRetriever:
    """In-memory Okapi BM25 + cosine retriever reusing the production RRF fusion function."""

    def __init__(self, chunks: list[_IndexedChunk], embedder: MockEmbeddingClient) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.doc_freqs: Counter[str] = Counter()
        for chunk in chunks:
            for token in set(chunk.tokens):
                self.doc_freqs[token] += 1
        self.avg_len = sum(len(c.tokens) for c in chunks) / max(1, len(chunks))

    def _cosine(self, a: Sequence[float], b: Sequence[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    def _bm25_scores(self, query_tokens: list[str]) -> list[tuple[_IndexedChunk, float]]:
        k1 = 1.5
        b = 0.75
        n_docs = len(self.chunks)
        scored: list[tuple[_IndexedChunk, float]] = []

        for chunk in self.chunks:
            tf = Counter(chunk.tokens)
            doc_len = len(chunk.tokens)
            score = 0.0
            for token in query_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                df = self.doc_freqs.get(token, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (doc_len / max(1.0, self.avg_len)))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((chunk, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        document_ids: Sequence[uuid.UUID] | None = None,
        vector_weight: float = 0.5,
        lexical_weight: float = 0.5,
    ) -> RetrievalResponse:
        _ = document_ids
        query_tokens = [tok.lower() for tok in _TOKEN_RE.findall(query) if len(tok) >= 2]
        lexical_pairs = self._bm25_scores(query_tokens) if mode in ("hybrid", "lexical") else []

        vector_hits: list[RankedCandidate] = []
        if mode in ("hybrid", "vector"):
            q_vec = self.embedder.embed_query(query)
            vec_pairs = [(c, self._cosine(q_vec, c.embedding)) for c in self.chunks]
            vec_pairs = [(c, s) for c, s in vec_pairs if s > 0.12]
            vec_pairs.sort(key=lambda pair: pair[1], reverse=True)
            vector_hits = [
                RankedCandidate(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    filename=c.filename,
                    chunk_index=c.chunk_index,
                    page_number=c.page_number,
                    section_title=c.section_title,
                    content=c.content,
                    score=score,
                    rank=idx,
                )
                for idx, (c, score) in enumerate(vec_pairs[: max(top_k * 4, 12)], start=1)
            ]

        lexical_hits = [
            RankedCandidate(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                section_title=c.section_title,
                content=c.content,
                score=score,
                rank=idx,
            )
            for idx, (c, score) in enumerate(lexical_pairs[: max(top_k * 4, 12)], start=1)
        ]

        results = reciprocal_rank_fusion(
            vector_hits,
            lexical_hits,
            k=60,
            vector_weight=1.0 if mode == "vector" else vector_weight,
            lexical_weight=1.0 if mode == "lexical" else lexical_weight,
            top_k=top_k,
        )
        return RetrievalResponse(query=query, mode=mode, retrieval_ms=0.0, results=results)


def _load_offline_chunks(docs_dir: Path, embedder: MockEmbeddingClient) -> list[_IndexedChunk]:
    indexed: list[_IndexedChunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        parsed = parse_document(path.name, path.read_bytes())
        drafts = chunk_sections(parsed.sections, chunk_size_chars=1000, chunk_overlap_chars=150)
        doc_id = uuid.uuid4()
        vectors = embedder.embed_texts([d.content for d in drafts])
        for draft, vec in zip(drafts, vectors, strict=True):
            token_text = f"{draft.section_title or ''} {draft.content}"
            tokens = [tok.lower() for tok in _TOKEN_RE.findall(token_text) if len(tok) >= 2]
            indexed.append(
                _IndexedChunk(
                    chunk_id=uuid.uuid4(),
                    document_id=doc_id,
                    filename=path.name,
                    chunk_index=draft.chunk_index,
                    page_number=draft.page_number,
                    section_title=draft.section_title,
                    content=draft.content,
                    embedding=vec,
                    tokens=tokens,
                )
            )
    return indexed


def _load_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Evaluation dataset at {dataset_path} must be a non-empty JSON array.")
    return data


def _evaluate_retrieval_modes(
    retriever: Any,
    dataset: list[dict[str, Any]],
    top_k: int,
) -> dict[str, RetrievalBenchmark]:
    answerable = [case for case in dataset if case["answerable"]]
    benchmarks: dict[str, RetrievalBenchmark] = {}
    for mode in ("lexical", "vector", "hybrid"):
        p_scores: list[float] = []
        r_scores: list[float] = []
        mrr_scores: list[float] = []
        for case in answerable:
            res = retriever.search(case["query"], top_k=top_k, mode=mode)
            docs = [item.filename for item in res.results]
            expected = case["expected_documents"]
            p_scores.append(precision_at_k(docs, expected, top_k))
            r_scores.append(recall_at_k(docs, expected, top_k))
            mrr_scores.append(reciprocal_rank(docs, expected))
        denom = max(1, len(answerable))
        benchmarks[mode] = RetrievalBenchmark(
            mode=mode,
            precision_at_k=round(sum(p_scores) / denom, 4),
            recall_at_k=round(sum(r_scores) / denom, 4),
            mrr=round(sum(mrr_scores) / denom, 4),
        )
    return benchmarks


def run_offline_evaluation(
    dataset_path: Path = REPO_ROOT / "eval" / "dataset.json",
    docs_dir: Path = REPO_ROOT / "data" / "sample_docs",
    top_k: int = 3,
) -> EvaluationReport:
    dataset = _load_dataset(dataset_path)
    embedder = MockEmbeddingClient(dimension=768)
    chunks = _load_offline_chunks(docs_dir, embedder)
    retriever = _InMemoryHybridRetriever(chunks, embedder)
    retrieval_results = _evaluate_retrieval_modes(retriever, dataset, top_k=top_k)

    settings = Settings(
        _env_file=None,
        privacy_mode="external_redacted",
        llm_provider="openai",
        embedding_provider="mock",
        pii_redaction_enabled=True,
        openai_api_key="sk-offline-eval-dummy",
    )
    redactor = get_pii_redactor(score_threshold=0.5)
    spy_llm = _SpyMockLlmClient()
    rag = RagService(
        retriever=retriever,  # type: ignore[arg-type]
        pii_redactor=redactor,
        llm_client=spy_llm,
        audit_repo=_NoOpAuditRepo(),  # type: ignore[arg-type]
        settings=settings,
    )

    faithfulness_scores: list[float] = []
    keyword_scores: list[float] = []
    total_pii_redacted = 0
    leaked_items: list[dict[str, Any]] = []

    async def run_cases() -> None:
        nonlocal total_pii_redacted
        for case in dataset:
            ans = await rag.answer(
                request_id=f"eval-{case['id']}",
                query=case["query"],
                top_k=top_k,
                mode="hybrid",
                language=case["language"],
            )
            total_pii_redacted += ans.pii_redaction.total_redactions
            context_passages = [c.excerpt for c in ans.citations]
            faithfulness_scores.append(
                citation_faithfulness(
                    ans.answer,
                    context_passages,
                    answerable=bool(case["answerable"]),
                )
            )
            if case["answerable"]:
                keyword_scores.append(keyword_coverage(ans.answer, case["expected_keywords"]))

            egress_texts = [m.content for m in spy_llm.last_messages] + context_passages
            leaks = count_pii_leaks(egress_texts, case.get("forbidden_pii", []))
            if leaks:
                leaked_items.append({"case_id": case["id"], "leaked": leaks})

    asyncio.run(run_cases())

    answerable_count = sum(1 for case in dataset if case["answerable"])
    return EvaluationReport(
        mode="offline",
        top_k=top_k,
        total_cases=len(dataset),
        answerable_cases=answerable_count,
        retrieval=retrieval_results,
        mean_faithfulness=round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4),
        mean_keyword_coverage=round(sum(keyword_scores) / max(1, len(keyword_scores)), 4),
        total_pii_redacted=total_pii_redacted,
        egress_pii_leaks=sum(len(item["leaked"]) for item in leaked_items),
        leaked_items=leaked_items,
    )


def run_live_evaluation(
    dataset_path: Path = REPO_ROOT / "eval" / "dataset.json",
    top_k: int = 3,
) -> EvaluationReport:
    from sqlalchemy.orm import Session

    from app.db.session import get_engine
    from app.services.audit import AuditRepository
    from app.services.embeddings import get_embedding_client
    from app.services.llm import get_llm_client

    dataset = _load_dataset(dataset_path)
    settings = get_settings()
    engine = get_engine(settings.database_url)
    embedder = get_embedding_client(settings)
    llm_client = get_llm_client(settings)
    redactor = get_pii_redactor(score_threshold=settings.pii_score_threshold)

    with Session(engine) as session:
        retriever = HybridRetriever(session=session, embedding_client=embedder, settings=settings)
        retrieval_results = _evaluate_retrieval_modes(retriever, dataset, top_k=top_k)
        rag = RagService(
            retriever=retriever,
            pii_redactor=redactor,
            llm_client=llm_client,
            audit_repo=AuditRepository(session=session),
            settings=settings,
        )

        faithfulness_scores: list[float] = []
        keyword_scores: list[float] = []
        total_pii_redacted = 0
        leaked_items: list[dict[str, Any]] = []

        async def run_cases() -> None:
            nonlocal total_pii_redacted
            for case in dataset:
                ans = await rag.answer(
                    request_id=f"live-eval-{case['id']}-{uuid.uuid4().hex[:6]}",
                    query=case["query"],
                    top_k=top_k,
                    mode="hybrid",
                    language=case["language"],
                )
                total_pii_redacted += ans.pii_redaction.total_redactions
                context_passages = [c.excerpt for c in ans.citations]
                faithfulness_scores.append(
                    citation_faithfulness(
                        ans.answer,
                        context_passages,
                        answerable=bool(case["answerable"]),
                    )
                )
                if case["answerable"]:
                    keyword_scores.append(keyword_coverage(ans.answer, case["expected_keywords"]))
                leaks = count_pii_leaks(
                    [ans.answer, *context_passages],
                    case.get("forbidden_pii", []),
                )
                if leaks:
                    leaked_items.append({"case_id": case["id"], "leaked": leaks})

        asyncio.run(run_cases())

    answerable_count = sum(1 for case in dataset if case["answerable"])
    return EvaluationReport(
        mode="live",
        top_k=top_k,
        total_cases=len(dataset),
        answerable_cases=answerable_count,
        retrieval=retrieval_results,
        mean_faithfulness=round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4),
        mean_keyword_coverage=round(sum(keyword_scores) / max(1, len(keyword_scores)), 4),
        total_pii_redacted=total_pii_redacted,
        egress_pii_leaks=sum(len(item["leaked"]) for item in leaked_items),
        leaked_items=leaked_items,
    )


def format_markdown_report(report: EvaluationReport) -> str:
    k = report.top_k
    lines = [
        f"## RAG & GDPR Evaluation Report (`mode={report.mode}`, `top_k={k}`, "
        f"`cases={report.total_cases}`)",
        "",
        "| Retrieval Mode | Precision@" + str(k) + " | Recall@" + str(k) + " | MRR |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode in ("lexical", "vector", "hybrid"):
        b = report.retrieval[mode]
        lines.append(f"| `{mode}` | {b.precision_at_k:.4f} | {b.recall_at_k:.4f} | {b.mrr:.4f} |")

    lines.extend(
        [
            "",
            "| End-to-End Metric (Hybrid RRF) | Value |",
            "| --- | ---: |",
            f"| Answer Faithfulness (Groundedness / Abstention) | {report.mean_faithfulness:.4f} |",
            f"| Expected Keyword Coverage | {report.mean_keyword_coverage:.4f} |",
            f"| Total PII Entities Redacted | {report.total_pii_redacted} |",
            f"| **Egress PII Leaks (Prompts + Citations)** | **{report.egress_pii_leaks}** |",
        ]
    )
    if report.leaked_items:
        lines.append("")
        lines.append("Leaked items: " + json.dumps(report.leaked_items, ensure_ascii=False))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval, faithfulness, and PII safety."
    )
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "eval" / "dataset.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--min-mrr", type=float, default=0.0)
    parser.add_argument("--min-faithfulness", type=float, default=0.0)
    parser.add_argument("--max-pii-leaks", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "offline":
        report = run_offline_evaluation(dataset_path=args.dataset, top_k=args.top_k)
    else:
        report = run_live_evaluation(dataset_path=args.dataset, top_k=args.top_k)

    print(format_markdown_report(report))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    failures: list[str] = []
    hybrid_mrr = report.retrieval["hybrid"].mrr
    if hybrid_mrr < args.min_mrr:
        failures.append(f"hybrid MRR {hybrid_mrr:.4f} < --min-mrr {args.min_mrr:.4f}")
    if report.mean_faithfulness < args.min_faithfulness:
        failures.append(
            f"faithfulness {report.mean_faithfulness:.4f} "
            f"< --min-faithfulness {args.min_faithfulness:.4f}"
        )
    if report.egress_pii_leaks > args.max_pii_leaks:
        failures.append(
            f"egress PII leaks {report.egress_pii_leaks} > --max-pii-leaks {args.max_pii_leaks}"
        )

    if failures:
        print("\nEVAL GATE FAILED:", "; ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
