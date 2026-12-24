import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";

vi.mock("../api/client", () => ({
  fetchHealth: vi.fn(async () => ({
    status: "ok",
    app: "gdpr-rag-assistant",
    version: "0.4.0",
    privacy_mode: "local",
    llm_provider: "ollama",
    embedding_provider: "ollama",
    pii_redaction_enabled: true,
  })),
  fetchReadiness: vi.fn(async () => ({
    status: "ready",
    database: true,
    pgvector: true,
    privacy_mode: "local",
    detail: null,
  })),
  listDocuments: vi.fn(async () => ({ items: [], total: 0, limit: 100, offset: 0 })),
  fetchPiiAudit: vi.fn(async () => ({ items: [], totals_by_entity_type: {} })),
  fetchQueryTraces: vi.fn(async () => ({ items: [] })),
  uploadDocument: vi.fn(),
  deleteDocument: vi.fn(),
  redactPii: vi.fn(),
  streamChat: vi.fn(),
}));

describe("App", () => {
  it("renders local privacy posture badge and switches across all four tabs", async () => {
    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("100% Local · ollama")).toBeInTheDocument();
    });
    expect(screen.getByText("DB + pgvector ready")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Documents" }));
    expect(screen.getByText("Upload Enterprise Document")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "PII Redaction Lab" }));
    expect(screen.getByText("PII Redaction Lab (Nothing Persisted)")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Audit & Traces" }));
    await waitFor(() => {
      expect(screen.getByText("Recent PII Redaction Audit Log (Metadata Only)")).toBeInTheDocument();
    });
    expect(screen.getByText("Recent RAG Query Traces")).toBeInTheDocument();
  });
});
