import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ChatWorkspace } from "../components/ChatWorkspace";

vi.mock("../api/client", () => ({
  streamChat: vi.fn(async (_req, handlers) => {
    handlers.onMetadata?.({
      request_id: "req-chat-42",
      privacy_mode: "local",
      llm_provider: "mock",
      model_name: "mock-gdpr-llm",
      citations: [
        {
          index: 1,
          chunk_id: "chunk-1",
          document_id: "doc-1",
          filename: "policy.md",
          chunk_index: 0,
          page_number: 1,
          section_title: "Retention",
          excerpt: "Records for <DE_IBAN_1> must be retained 10 years.",
          rrf_score: 0.0164,
          matched_by: "hybrid",
        },
        {
          index: 2,
          chunk_id: "chunk-2",
          document_id: "doc-2",
          filename: "notes.md",
          chunk_index: 0,
          page_number: null,
          section_title: "Exceptions",
          excerpt: "Statutory duties still apply.",
          rrf_score: 0.0121,
          matched_by: "lexical",
        },
      ],
      pii_redaction: {
        applied: true,
        total_redactions: 1,
        counts_by_type: { DE_IBAN: 1 },
        engine_mode: "presidio_rules_blank_nlp",
        entities: [
          {
            entity_type: "DE_IBAN",
            start: 12,
            end: 39,
            score: 0.95,
            placeholder: "<DE_IBAN_1>",
          },
        ],
      },
    });
    handlers.onToken?.({ delta: "Keep records for " });
    handlers.onToken?.({ delta: "<DE_IBAN_1> for 10 years [1]." });
    handlers.onDone?.({
      request_id: "req-chat-42",
      usage: { prompt_tokens: 40, completion_tokens: 12, estimated_cost_usd: 0 },
      timings: { retrieval_ms: 8, pii_ms: 3, llm_ms: 11, total_ms: 22 },
      citation_count: 2,
    });
  }),
}));

describe("ChatWorkspace", () => {
  it("streams answer, highlights clicked inline citation, and opens PII shield", async () => {
    const user = userEvent.setup();
    render(<ChatWorkspace documents={[]} />);

    const input = screen.getByLabelText("Ask a question");
    await user.type(input, "How long are records kept?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "[1]" })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "[1]" }));
    expect(screen.getByTestId("citation-card-1")).toHaveAttribute("data-highlighted", "true");
    expect(screen.getByTestId("citation-card-2")).toHaveAttribute("data-highlighted", "false");

    await user.click(screen.getByRole("button", { name: "1 PII redacted" }));
    expect(screen.getByText("DE_IBAN: 1")).toBeInTheDocument();
    expect(screen.getByText(/presidio_rules_blank_nlp/)).toBeInTheDocument();
  });
});
