from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy.orm import Session  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.session import get_engine  # noqa: E402
from app.services.embeddings import get_embedding_client  # noqa: E402
from app.services.ingestion import IngestionService  # noqa: E402

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf"}


def detect_language(path: Path) -> str:
    lower = path.name.lower()
    if "ai_governance" in lower or "_en" in lower:
        return "en"
    return "de"


def seed_corpus(docs_dir: Path, force_reindex: bool = False) -> tuple[int, int, int]:
    """Idempotently ingest all supported documents from docs_dir into PostgreSQL."""
    settings = get_settings()
    engine = get_engine(settings.database_url)
    embedder = get_embedding_client(settings)

    files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported documents found in {docs_dir}")
        return 0, 0, 0

    indexed = 0
    deduplicated = 0
    total_chunks = 0

    with Session(engine) as session:
        service = IngestionService(session=session, embedding_client=embedder, settings=settings)
        for path in files:
            language = detect_language(path)
            result = service.ingest_file(path, language=language, force_reindex=force_reindex)
            total_chunks += result.chunk_count
            if result.deduplicated:
                deduplicated += 1
                print(f"[SKIP] {path.name} (deduplicated, {result.chunk_count} chunks)")
            else:
                indexed += 1
                print(f"[OK]   {path.name} (indexed, {result.chunk_count} chunks, lang={language})")

    print(f"\nSummary: indexed={indexed}, deduplicated={deduplicated}, total_chunks={total_chunks}")
    return indexed, deduplicated, total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed enterprise sample documents into pgvector.")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=REPO_ROOT / "data" / "sample_docs",
        help="Directory containing sample documents (.md, .txt, .pdf).",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Re-chunk and re-embed documents even if their SHA-256 hash already exists.",
    )
    args = parser.parse_args()
    seed_corpus(args.docs_dir, force_reindex=args.force_reindex)


if __name__ == "__main__":
    main()
