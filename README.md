# GDPR-Aware Enterprise RAG Assistant

A privacy-first Retrieval-Augmented Generation (RAG) assistant designed for German and EU enterprise environments, addressing the two primary blockers to production AI adoption: **data privacy (GDPR / EU AI Act)** and **hallucinations**.

## Problem Statement

Enterprise teams in Germany need to query internal technical manuals and compliance policies without leaking personal data (names, emails, IBANs, phone numbers) to external LLM APIs or trusting ungrounded answers. This project enforces privacy guardrails at the configuration and middleware layers, supports 100% local execution via Ollama, logs audit metadata without storing raw PII, and backs answers with hybrid retrieval and verifiable citations.

## Architecture

```mermaid
flowchart LR
    UI["React + Vite UI"] --> API["FastAPI Backend\n(Request ID, Config Guardrails)"]
    API --> PII["PII Redaction Middleware\n(M3: Presidio / spaCy)"]
    PII --> RET["Hybrid Retrieval (RRF)\n(M2: Full-Text + pgvector)"]
    RET --> DB[("PostgreSQL 16\npgvector HNSW + tsvector GIN\npii_audit_logs + query_traces")]
    PII --> LLM_LOCAL["Ollama (Local LLM & Embeddings)"]
    PII -. "Redacted egress only" .-> LLM_EXT["OpenAI-Compatible API"]
```

## Tech Choices & Tradeoffs

| Choice | Why | Tradeoff |
| --- | --- | --- |
| **PostgreSQL 16 + `pgvector`** | Single ACID database for documents, HNSW vectors, full-text `tsvector` GIN index, audit logs, and traces. | Less specialized tuning than dedicated vector DBs at billions of vectors, but ideal for enterprise RAG scale and operational simplicity. |
| **Sync SQLAlchemy 2.0 + `psycopg[binary]`** | Reliable cross-platform execution (including Windows without `ProactorEventLoop` issues) and clean Alembic support. | Slightly lower peak concurrency than pure async drivers for massive I/O fan-out; well-suited for threadpooled FastAPI endpoints. |
| **`'simple'` `tsvector` configuration** | Handles mixed German/English enterprise corpora and technical identifiers without destructive stemming. | Lower recall for heavy morphological inflections compared to language-specific stemmers. |
| **Local-first Ollama + redacted egress** | Enables 100% on-prem/GDPR-local operation while permitting external OpenAI-compatible APIs only when PII redaction is enabled. | Local inference depends on host GPU/CPU; external mode requires explicit `PRIVACY_MODE=external_redacted`. |
| **Separate `rag_admin` / `rag_app` DB roles** | Least-privilege runtime access: migrations run as `rag_admin`, while the API runs as `rag_app` without DDL rights. | Requires an explicit migration step before API startup (automated in `docker-compose.yml`). |

## Quickstart

### Local Python Setup (with `uv`)

```bash
uv sync --python 3.12
cp .env.example .env
```

### Run Checks Without Docker

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not integration" -v
```

### One-Command Docker Stack

```bash
# API + PostgreSQL (pgvector) + automatic Alembic migration
docker compose up --build

# Include local Ollama service
docker compose --profile local-llm up --build
```

Verify the stack:
- Web UI (React + Vite + Nginx): `http://localhost:5173`
- Liveness: `GET http://localhost:8000/health`
- Readiness (DB + `pgvector`): `GET http://localhost:8000/ready`

### Frontend Local Dev (with Vite proxy to port 8000)

```bash
cd frontend
npm install
npm run dev
```

Frontend verification:

```bash
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

### API Examples (M2)

```bash
# Upload a Markdown, TXT, or PDF document (idempotent by SHA-256)
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@policy.md" \
  -F "language=de"

# List indexed documents
curl http://localhost:8000/api/v1/documents

# Hybrid full-text + pgvector search (RRF)
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Aufbewahrungsfristen DSGVO", "top_k": 5, "mode": "hybrid"}'
```

### API Examples (M3)

```bash
# Preview GDPR PII detection & redaction (nothing persisted)
curl -X POST http://localhost:8000/api/v1/pii/redact \
  -H "Content-Type: application/json" \
  -d '{"text": "Herr Max Mustermann, IBAN DE89 3704 0044 0532 0130 00, max@example.de", "language": "de"}'

# Grounded RAG chat (sync JSON with citations & PII summary)
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Wie lange werden Belege aufbewahrt?", "language": "de"}'

# Grounded RAG chat (Server-Sent Events streaming)
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Wie lange werden Belege aufbewahrt?", "language": "de"}'

# Inspect GDPR audit logs (counts only) & query latency/cost traces
curl http://localhost:8000/api/v1/audit/pii
curl http://localhost:8000/api/v1/audit/traces
```

## Milestone Progress

- [x] **M1 (`v0.1.0`)**: Repo skeleton, PostgreSQL/`pgvector` schema & Alembic migrations, FastAPI app with GDPR config guardrails, structured logging, Docker Compose, and GitHub Actions CI.
- [x] **M2 (`v0.2.0`)**: Document ingestion (PDF/Markdown/TXT), section-aware overlapping chunking, embedding client abstraction (`mock`/`ollama`/`openai`), idempotent SHA-256 pipeline, and hybrid full-text + `pgvector` retrieval (RRF).
- [x] **M3 (`v0.3.0`)**: Microsoft Presidio PII redaction with German recognizers (`DE_IBAN` MOD-97, phone, `DE_TAX_ID`, honorific/label names), GDPR audit logging (counts only), async LLM streaming (`mock`/`ollama`/`openai`), and SSE RAG chat endpoints.
- [x] **M4 (`v0.4.0`)**: React + Vite + TypeScript UI with live SSE streaming, clickable inline citations, PII Redaction Lab, document upload/management, GDPR audit & trace dashboard, Nginx Docker image, and CI job.
- [ ] **M5**: Automated evaluation (`eval.py`), observability polish, and recruiter-ready docs/demos.
