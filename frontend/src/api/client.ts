import { parseSseStream, type SseHandlers } from "./sse";
import type {
  ChatRequest,
  DocumentListResponse,
  DocumentUploadResponse,
  HealthResponse,
  PiiAuditSummaryResponse,
  PiiRedactResponse,
  QueryTraceListResponse,
  ReadinessResponse,
  SupportedLanguage,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string };
    if (body && typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // Fallback to HTTP status text when response body is not JSON.
  }
  return `${response.status} ${response.statusText}`.trim();
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/health");
}

export async function fetchReadiness(): Promise<ReadinessResponse> {
  const response = await fetch(`${API_BASE}/ready`);
  if (response.status === 200 || response.status === 503) {
    return (await response.json()) as ReadinessResponse;
  }
  throw new Error(await readErrorDetail(response));
}

export async function listDocuments(limit = 50, offset = 0): Promise<DocumentListResponse> {
  return fetchJson<DocumentListResponse>(`/api/v1/documents?limit=${limit}&offset=${offset}`);
}

export async function uploadDocument(
  file: File,
  language: SupportedLanguage,
  forceReindex = false,
): Promise<DocumentUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("language", language);
  form.append("force_reindex", String(forceReindex));

  const response = await fetch(`${API_BASE}/api/v1/documents/upload`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as DocumentUploadResponse;
}

export async function deleteDocument(documentId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  if (!response.ok && response.status !== 204) {
    throw new Error(await readErrorDetail(response));
  }
}

export async function redactPii(
  text: string,
  language: SupportedLanguage,
): Promise<PiiRedactResponse> {
  return fetchJson<PiiRedactResponse>("/api/v1/pii/redact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language }),
  });
}

export async function fetchPiiAudit(limit = 50): Promise<PiiAuditSummaryResponse> {
  return fetchJson<PiiAuditSummaryResponse>(`/api/v1/audit/pii?limit=${limit}`);
}

export async function fetchQueryTraces(limit = 50): Promise<QueryTraceListResponse> {
  return fetchJson<QueryTraceListResponse>(`/api/v1/audit/traces?limit=${limit}`);
}

export async function streamChat(
  request: ChatRequest,
  handlers: SseHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(request),
    signal,
  });

  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable in this browser.");
  }

  await parseSseStream(response.body, handlers);
}
