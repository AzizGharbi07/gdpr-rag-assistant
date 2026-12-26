# GDPR-Aware Enterprise RAG Assistant (`v1.0.0`)

[![CI](https://github.com/AzizGharbi07/gdpr-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/AzizGharbi07/gdpr-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![Presidio](https://img.shields.io/badge/Microsoft%20Presidio-GDPR%20PII-0F766E)
![React](https://img.shields.io/badge/React-TypeScript%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

A production-structured Retrieval-Augmented Generation (RAG) system designed for German and EU enterprise environments, solving the two biggest blockers to AI adoption: **data privacy (GDPR / EU AI Act)** and **hallucinations**.

Built with **Python 3.12 · FastAPI · PostgreSQL 16 (`pgvector`) · Microsoft Presidio · Ollama / OpenAI-compatible SSE · React + Vite + TypeScript · Docker Compose · GitHub Actions CI**.

---

## Problem Statement

Enterprise teams in Germany need to query internal technical manuals, HR handbooks, and DSGVO compliance policies without leaking personal data (names, emails, IBANs, phone numbers, tax IDs) to external LLM APIs or trusting ungrounded answers.

This assistant enforces privacy **at the architecture level** rather than by convention:
- **100% local-first mode** via Ollama (zero data egress) or **redacted external egress** enforced by startup config validation (`PRIVACY_MODE=external_redacted` requires `PII_REDACTION_ENABLED=true`).
- **Automated Microsoft Presidio PII redaction** with custom German/EU recognizers (`DE_IBAN` with ISO 13616 MOD-97 checksum validation, German phone numbers, context-gated `DE_TAX_ID`, honorific/label-prefixed names, and RFC-2606/internal corporate emails).
- **Zero raw PII persisted in audit logs or application logs** — only entity types, offsets, counts, request IDs, latency, tokens, and cost.
- **Grounded answers with clickable inline citations** backed by hybrid full-text (`tsvector` GIN) + vector (`pgvector` HNSW) retrieval fused with weighted Reciprocal Rank Fusion (RRF).
- **CI-enforced automated evaluation (`eval/eval.py`)** verifying retrieval quality, answer faithfulness/abstention, and **zero egress PII leaks** on every push and pull request.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite + TypeScript\n(Nginx Unbuffered SSE Proxy)"] --> API["FastAPI Backend\n(X-Request-ID + GDPR Config Guardrails)"]
    API --> ING["Idempotent Ingestion\n(PDF / MD / TXT + SHA-256)"]
    API --> RET["Hybrid Retrieval (RRF)\npgvector HNSW + tsvector GIN"]
    RET --> PII["Microsoft Presidio Redactor\n(DE_IBAN, Phone, Tax ID, Email, Names)"]
    ING --> DB[("PostgreSQL 16 + pgvector\nLeast-Privilege rag_app Role\npii_audit_logs + query_traces")]
    RET --> DB
    PII --> AUDIT["GDPR Audit Logs\n(Counts Only — Zero Raw PII)"]
    AUDIT --> DB
    PII --> LLM_LOCAL["Ollama (100% Local LLM & Embeddings)"]
    PII -. "Redacted egress only" .-> LLM_EXT["OpenAI-Compatible API"]
```

---

## Measured Evaluation Results (`eval/eval.py`)

Automated offline benchmark over the 12-case German/English evaluation dataset ([eval/dataset.json](eval/dataset.json)) against the fictional *RheinMain Tech GmbH (Darmstadt)* corpus ([data/sample_docs/](data/sample_docs/)) using real `parse_document`, `chunk_sections`, `MockEmbeddingClient`, `reciprocal_rank_fusion`, Microsoft Presidio `PiiRedactor`, and `RagService` (simulating external egress):

| Retrieval Mode | Precision@3 | Recall@3 | MRR |
| --- | ---: | ---: | ---: |
| `lexical` (Okapi BM25) | 0.6364 | 1.0000 | 1.0000 |
| `vector` (cosine similarity) | 0.6364 | 1.0000 | 1.0000 |
| `hybrid` (RRF `k=60`) | 0.6364 | 1.0000 | 1.0000 |

| End-to-End Metric (Hybrid RRF) | Value |
| --- | ---: |
| Answer Faithfulness (Groundedness / Abstention) | 0.8762 |
| Expected Keyword Coverage | 0.5152 |
| Total PII Entities Redacted | 16 |
| **Egress PII Leaks (Prompts + Citations)** | **0** |

> **Real bug caught by CI evaluation:** The initial `eval/eval.py` run caught **5 egress PII leaks** — Presidio's built-in `EmailRecognizer` rejected `.example` private-TLD corporate addresses, and `ContextualPersonRecognizer` missed English `Contact: Dr. <Name>` labels. Adding `StrictEmailRecognizer` and fixed-width English/titled label lookbehinds closed all 5 leaks (`5 → 0`) before `v1.0.0`.

> *Note:* Offline mode uses deterministic feature-hashing embeddings and a grounded `MockLlmClient` so CI runs deterministically with zero API keys. Run `uv run python eval/eval.py --mode live` against a running PostgreSQL + Ollama/OpenAI stack to benchmark live model quality.

---

## Key Engineering Highlights

- **Defense-in-Depth GDPR Guardrails:** `Settings` fails fast at startup if `PRIVACY_MODE=local` is paired with an external OpenAI provider, if `PII_REDACTION_ENABLED=false` with external egress, or if `OPENAI_API_KEY` is missing. `RagService` additionally enforces redaction before any external LLM prompt and inside returned citation excerpts.
- **Least-Privilege PostgreSQL Roles:** `migrate` runs Alembic migrations as `rag_admin`; the runtime API connects as `rag_app` with DML-only permissions (`SELECT`, `INSERT`, `UPDATE`, `DELETE`) and zero DDL rights.
- **Idempotent Ingestion:** Documents are deduplicated by SHA-256 content hash (`201 Created` for new documents, `200 OK` with `deduplicated: true` on safe re-uploads).
- **Real-Time SSE Streaming:** FastAPI streams `metadata`, `token`, `done`, and `error` events over `text/event-stream`; Nginx disables `proxy_buffering` and `proxy_cache` so tokens stream smoothly in production Docker builds.
- **Zero-Warning Test Suite:** Automated checks across backend (`ruff`, `pytest`), automated RAG/GDPR evaluation (`eval.py`), live `pgvector` integration tests in CI, and frontend (`tsc --noEmit`, `vitest`, `vite build`).

---

## Tech Choices & Tradeoffs

| Choice | Why | Tradeoff |
| --- | --- | --- |
| **PostgreSQL 16 + `pgvector`** | Single ACID store for documents, HNSW vectors, `'simple'` `tsvector` GIN full-text index, audit logs, and traces. | Less specialized tuning than dedicated vector DBs at billion-vector scale, ideal for enterprise RAG simplicity. |
| **Sync SQLAlchemy 2.0 + `psycopg[binary]`** | Reliable cross-platform execution (including Windows without `ProactorEventLoop` issues) and clean Alembic support. | Slightly lower peak concurrency than pure async drivers for massive I/O fan-out; well-suited for threadpooled FastAPI endpoints. |
| **`'simple'` `tsvector` config** | Preserves mixed German/English enterprise corpora and technical identifiers without destructive stemming. | Lower recall on heavy morphological inflections compared to language-specific stemmers. |
| **Blank spaCy NLP + Presidio Rules** | Fast cold start and zero mandatory large model downloads while delivering deterministic German compliance detection; auto-upgrades to `SpacyNlpEngine` if `de_core_news_sm` + `en_core_web_sm` are installed. | Lower recall on untitled free-form names compared to full NER models. |
| **React + Vite + TypeScript SPA** | Full control over clickable inline citations, PII placeholder badges, streaming abort handling, and clean Nginx containerization. | Slightly more setup than Python-only UI frameworks like Chainlit. |

---

## Quickstart

### 1. One-Command Docker Stack

```bash
cp .env.example .env

# Full stack: PostgreSQL (pgvector) + Alembic migration + FastAPI + React/Nginx UI
docker compose up --build

# Include local Ollama service
docker compose --profile local-llm up --build
```

Open:
- **Web UI:** `http://localhost:5173`
- **API Docs (Swagger):** `http://localhost:8000/docs`
- **Liveness / Readiness:** `GET http://localhost:8000/health` · `GET http://localhost:8000/ready`

### 2. Seed the Sample German/English Enterprise Corpus

```bash
uv run python scripts/seed_corpus.py
```

Re-running is completely safe — duplicate files are skipped via SHA-256 deduplication (`--force-reindex` overrides).

### 3. Local Development (Without Docker)

**Backend:**
```bash
uv sync --python 3.12
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not integration" -v
uv run python eval/eval.py --mode offline --top-k 3 --min-mrr 0.7 --min-faithfulness 0.7 --max-pii-leaks 0
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev        # Vite dev server on http://localhost:5173 (proxies /api to :8000)
npm run typecheck
npm test
npm run build
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Container liveness probe & active privacy posture |
| `GET` | `/ready` | PostgreSQL connectivity & `pgvector` extension readiness |
| `POST` | `/api/v1/documents/upload` | Idempotent upload (`.pdf`, `.md`, `.markdown`, `.txt`; `201` new / `200` deduplicated) |
| `GET` | `/api/v1/documents` | Paginated document list |
| `GET` | `/api/v1/documents/{document_id}` | Single document metadata |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document and cascade-delete chunks |
| `POST` | `/api/v1/search` | Hybrid (`RRF`), `vector`, or `lexical` search with score provenance |
| `POST` | `/api/v1/pii/redact` | Live GDPR PII redaction preview (nothing persisted) |
| `POST` | `/api/v1/chat` | Grounded RAG answer (sync JSON with citations, PII summary, usage & timings) |
| `POST` | `/api/v1/chat/stream` | Grounded RAG streaming over SSE (`metadata`, `token`, `done`, `error`) |
| `GET` | `/api/v1/audit/pii` | Count-only PII redaction audit records & aggregated entity totals |
| `GET` | `/api/v1/audit/traces` | Per-query latency breakdown, token counts, cost, and status |

### Example `curl` Workflow

```bash
# Preview German PII redaction (nothing persisted)
curl -X POST http://localhost:8000/api/v1/pii/redact \
  -H "Content-Type: application/json" \
  -d '{"text": "Herr Max Mustermann, IBAN DE89 3704 0044 0532 0130 00, max@example.de", "language": "de"}'

# Upload a policy document
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@data/sample_docs/01_datenschutzrichtlinie_dsgvo.md" \
  -F "language=de"

# Hybrid full-text + pgvector search
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Aufbewahrungsfristen Buchungsbelege", "top_k": 3, "mode": "hybrid"}'

# Grounded RAG streaming (SSE)
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Wie lange werden Rechnungen aufbewahrt?", "language": "de"}'
```

---

## Project Structure

```text
.
├── backend/
│   ├── alembic/                  # Reversible pgvector migrations (0001_initial_schema)
│   ├── app/
│   │   ├── api/routes/           # health, documents, search, pii, chat (SSE), audit
│   │   ├── core/                 # GDPR config guardrails & structlog setup
│   │   ├── db/                   # SQLAlchemy 2.0 models (GIN + HNSW + audit/traces)
│   │   ├── schemas/              # Pydantic v2 request/response contracts
│   │   └── services/
│   │       ├── ingestion/        # PDF/MD/TXT parsers, overlapping chunker, SHA-256 pipeline
│   │       ├── pii/              # Presidio redactor + German/EU recognizers
│   │       ├── embeddings.py     # Mock / Ollama / OpenAI embedding clients
│   │       ├── llm.py            # Mock / Ollama NDJSON / OpenAI SSE streaming clients
│   │       ├── retrieval.py      # Hybrid pgvector + full-text RRF retriever
│   │       ├── audit.py          # Count-only PII audit & query trace repository
│   │       └── rag.py            # Grounded RAG orchestrator
│   ├── tests/                    # 50 unit tests + 4 live pgvector integration tests
│   └── Dockerfile
├── frontend/
│   ├── src/api/                  # Typed REST client & chunk-safe SSE parser
│   ├── src/components/           # Header, ChatWorkspace, InspectorPanel, Documents, PiiLab, Audit
│   ├── src/__tests__/            # Vitest + Testing Library suite (6 tests)
│   ├── nginx.conf                # Unbuffered SSE reverse proxy
│   └── Dockerfile
├── data/sample_docs/             # Synthetic German & English enterprise policy corpus
├── eval/                         # Automated eval.py runner, metrics & 12-case dataset.json
├── scripts/seed_corpus.py        # Idempotent corpus seeder CLI
├── docker/postgres/init.sql      # pgvector extension & least-privilege rag_app role
├── docker-compose.yml            # db + migrate + api + frontend (+ optional local-llm ollama)
└── .github/workflows/ci.yml      # Ruff, pytest, eval.py gate, pgvector IT, Vitest & Vite build
```

---

## Milestone Delivery History

- [x] **M1 (`v0.1.0`)**: Repo skeleton, PostgreSQL/`pgvector` schema & Alembic migrations, least-privilege roles, FastAPI GDPR guardrails, structured logging, Docker Compose & CI.
- [x] **M2 (`v0.2.0`)**: PDF/Markdown/TXT parsers, overlapping section-aware chunker, embedding clients (`mock`/`ollama`/`openai`), idempotent SHA-256 ingestion pipeline, and hybrid full-text + `pgvector` RRF retrieval.
- [x] **M3 (`v0.3.0`)**: Microsoft Presidio PII redaction with German recognizers (`DE_IBAN` MOD-97, phone, `DE_TAX_ID`, contextual names, strict email), count-only audit logging, async LLM streaming (`mock`/`ollama`/`openai`), and SSE chat APIs.
- [x] **M4 (`v0.4.0`)**: React + Vite + TypeScript UI with live SSE streaming, clickable inline citations, PII Redaction Lab, document upload/management, GDPR audit & trace dashboard, Nginx Docker image, and frontend CI job.
- [x] **M5 (`v1.0.0`)**: German/English sample enterprise corpus, idempotent seeder script, automated `eval/eval.py` benchmark & CI regression gate (closing 5 real PII leaks found in evaluation), and recruiter-ready documentation.
