export type PrivacyMode = "local" | "external_redacted";
export type ProviderType = "ollama" | "openai" | "mock";
export type RetrievalMode = "hybrid" | "vector" | "lexical";
export type MatchedBy = "hybrid" | "vector" | "lexical";
export type SupportedLanguage = "de" | "en";

export interface HealthResponse {
  status: "ok";
  app: string;
  version: string;
  privacy_mode: PrivacyMode;
  llm_provider: ProviderType;
  embedding_provider: ProviderType;
  pii_redaction_enabled: boolean;
}

export interface ReadinessResponse {
  status: "ready" | "degraded";
  database: boolean;
  pgvector: boolean;
  privacy_mode: PrivacyMode;
  detail: string | null;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  source_path: string;
  content_type: string;
  sha256_hash: string;
  language: string;
  chunk_count: number;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  content_type: string;
  sha256_hash: string;
  language: string;
  chunk_count: number;
  status: string;
  deduplicated: boolean;
}

export interface DocumentListResponse {
  items: DocumentSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface PiiEntitySpan {
  entity_type: string;
  start: number;
  end: number;
  score: number;
  placeholder: string;
}

export interface PiiRedactResponse {
  redacted_text: string;
  entities: PiiEntitySpan[];
  counts_by_type: Record<string, number>;
  total_redactions: number;
  duration_ms: number;
  engine_mode: string;
}

export interface PiiRedactionSummary {
  applied: boolean;
  total_redactions: number;
  counts_by_type: Record<string, number>;
  engine_mode: string;
  entities: PiiEntitySpan[];
}

export interface PiiAuditLogItem {
  id: string;
  request_id: string;
  direction: string;
  entity_type: string;
  redaction_count: number;
  privacy_mode: string;
  provider: string;
  created_at: string;
}

export interface PiiAuditSummaryResponse {
  items: PiiAuditLogItem[];
  totals_by_entity_type: Record<string, number>;
}

export interface QueryTraceItem {
  id: string;
  request_id: string;
  privacy_mode: string;
  llm_provider: string;
  model_name: string;
  prompt_tokens: number;
  completion_tokens: number;
  retrieval_ms: number;
  pii_ms: number;
  llm_ms: number;
  total_ms: number;
  estimated_cost_usd: number;
  citation_count: number;
  status: string;
  created_at: string;
}

export interface QueryTraceListResponse {
  items: QueryTraceItem[];
}

export interface CitationItem {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  page_number: number | null;
  section_title: string | null;
  excerpt: string;
  rrf_score: number;
  matched_by: MatchedBy;
}

export interface LlmUsage {
  prompt_tokens: number;
  completion_tokens: number;
  estimated_cost_usd: number;
}

export interface RagTimings {
  retrieval_ms: number;
  pii_ms: number;
  llm_ms: number;
  total_ms: number;
}

export interface ChatRequest {
  query: string;
  top_k?: number;
  mode?: RetrievalMode;
  document_ids?: string[] | null;
  language?: SupportedLanguage;
  temperature?: number;
}

export interface ChatResponse {
  request_id: string;
  answer: string;
  privacy_mode: string;
  llm_provider: string;
  model_name: string;
  citations: CitationItem[];
  pii_redaction: PiiRedactionSummary;
  usage: LlmUsage;
  timings: RagTimings;
}

export interface StreamMetadataEvent {
  request_id: string;
  privacy_mode: string;
  llm_provider: string;
  model_name: string;
  citations: CitationItem[];
  pii_redaction: PiiRedactionSummary;
}

export interface StreamTokenEvent {
  delta: string;
}

export interface StreamDoneEvent {
  request_id: string;
  usage: LlmUsage;
  timings: RagTimings;
  citation_count: number;
}

export interface StreamErrorEvent {
  detail: string;
}
