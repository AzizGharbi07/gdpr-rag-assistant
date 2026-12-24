import { useRef, useState, type FormEvent } from "react";
import { streamChat } from "../api/client";
import type {
  CitationItem,
  DocumentSummary,
  LlmUsage,
  PiiRedactionSummary,
  RagTimings,
  RetrievalMode,
  SupportedLanguage,
} from "../api/types";
import { InspectorPanel, type InspectorTab } from "./InspectorPanel";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  requestId?: string;
  citations?: CitationItem[];
  piiRedaction?: PiiRedactionSummary;
  usage?: LlmUsage;
  timings?: RagTimings;
  streaming?: boolean;
  error?: string;
}

interface ChatWorkspaceProps {
  documents: DocumentSummary[];
}

const STARTER_PROMPTS: Array<{ label: string; prompt: string; language: SupportedLanguage }> = [
  {
    label: "DE · Retention Policy",
    prompt: "Wie lange gelten die Aufbewahrungsfristen laut Datenschutzrichtlinie?",
    language: "de",
  },
  {
    label: "DE · PII Redaction Demo",
    prompt:
      "Bitte pruefe die Zahlungsdaten fuer Herr Max Mustermann (DE89 3704 0044 0532 0130 00).",
    language: "de",
  },
  {
    label: "EN · GDPR Requirements",
    prompt: "What are the data retention and GDPR compliance requirements?",
    language: "en",
  },
];

function renderAssistantContent(
  text: string,
  selectedCitationIndex: number | null,
  onClickCitation: (index: number) => void,
) {
  const segments = text.split(/(\[\d+\]|<[A-Z_]+_\d+>)/g);
  return segments.map((segment, idx) => {
    const citeMatch = /^\[(\d+)\]$/.exec(segment);
    if (citeMatch) {
      const citationNumber = Number(citeMatch[1]);
      return (
        <button
          key={idx}
          type="button"
          className={`citation-pill ${selectedCitationIndex === citationNumber ? "active" : ""}`}
          onClick={(e) => {
            e.stopPropagation();
            onClickCitation(citationNumber);
          }}
        >
          {segment}
        </button>
      );
    }

    if (/^<[A-Z_]+_\d+>$/.test(segment)) {
      return (
        <span key={idx} className="pii-pill">
          {segment}
        </span>
      );
    }

    return <span key={idx}>{segment}</span>;
  });
}

export function ChatWorkspace({ documents }: ChatWorkspaceProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [language, setLanguage] = useState<SupportedLanguage>("de");
  const [topK, setTopK] = useState(5);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
  const [selectedCitationIndex, setSelectedCitationIndex] = useState<number | null>(null);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("sources");
  const abortRef = useRef<AbortController | null>(null);

  const selectedMessage =
    messages.find((m) => m.id === selectedMessageId && m.role === "assistant") ??
    [...messages].reverse().find((m) => m.role === "assistant") ??
    null;

  async function submitPrompt(rawPrompt: string, overrideLang?: SupportedLanguage) {
    const query = rawPrompt.trim();
    if (!query || isStreaming) {
      return;
    }

    const activeLang = overrideLang ?? language;
    const userId = `u-${Date.now()}`;
    const assistantId = `a-${Date.now() + 1}`;

    setErrorBanner(null);
    setInput("");
    setMessages((prev) => [
      ...prev,
      { id: userId, role: "user", content: query },
      { id: assistantId, role: "assistant", content: "", streaming: true, citations: [] },
    ]);
    setSelectedMessageId(assistantId);
    setSelectedCitationIndex(null);
    setInspectorTab("sources");
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        {
          query,
          top_k: topK,
          mode,
          language: activeLang,
          document_ids: selectedDocId ? [selectedDocId] : null,
        },
        {
          onMetadata: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      requestId: meta.request_id,
                      citations: meta.citations,
                      piiRedaction: meta.pii_redaction,
                    }
                  : m,
              ),
            );
          },
          onToken: (tok) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: `${m.content}${tok.delta}` } : m,
              ),
            );
          },
          onDone: (done) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      usage: done.usage,
                      timings: done.timings,
                    }
                  : m,
              ),
            );
          },
          onError: (err) => {
            setErrorBanner(err.detail);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, streaming: false, error: err.detail } : m,
              ),
            );
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const detail = err instanceof Error ? err.message : "Failed to stream response.";
        setErrorBanner(detail);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, streaming: false, error: detail } : m,
          ),
        );
      } else {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
        );
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
      );
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void submitPrompt(input);
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  return (
    <div className="chat-layout">
      <section className="card chat-card" aria-label="RAG chat workspace">
        <div className="card-header">
          <div className="controls-bar">
            <label className="control-label">
              Mode
              <select
                className="control-select"
                value={mode}
                onChange={(e) => setMode(e.target.value as RetrievalMode)}
              >
                <option value="hybrid">Hybrid (RRF)</option>
                <option value="vector">Vector (pgvector)</option>
                <option value="lexical">Lexical (FTS)</option>
              </select>
            </label>

            <label className="control-label">
              Language
              <select
                className="control-select"
                value={language}
                onChange={(e) => setLanguage(e.target.value as SupportedLanguage)}
              >
                <option value="de">Deutsch (DE)</option>
                <option value="en">English (EN)</option>
              </select>
            </label>

            <label className="control-label">
              Top-K
              <select
                className="control-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              >
                <option value={3}>3</option>
                <option value={5}>5</option>
                <option value={8}>8</option>
              </select>
            </label>

            <label className="control-label">
              Document
              <select
                className="control-select"
                value={selectedDocId}
                onChange={(e) => setSelectedDocId(e.target.value)}
              >
                <option value="">All documents</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.filename}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        {errorBanner && (
          <div className="card-body" style={{ paddingBottom: 0 }}>
            <div className="banner banner-error" role="alert">
              <span>{errorBanner}</span>
              <button type="button" className="btn btn-sm" onClick={() => setErrorBanner(null)}>
                Dismiss
              </button>
            </div>
          </div>
        )}

        <div className="messages-scroll">
          {messages.length === 0 ? (
            <div className="empty-state">
              <h2>Ask grounded questions over enterprise documents</h2>
              <p>
                Queries and retrieved chunks pass through Microsoft Presidio PII redaction before
                reaching the LLM. Every factual statement links back to its source chunk.
              </p>
              <div className="starter-grid">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    className="starter-btn"
                    onClick={() => {
                      setLanguage(item.language);
                      void submitPrompt(item.prompt, item.language);
                    }}
                  >
                    <strong>{item.label}</strong>
                    <div className="muted">{item.prompt}</div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="message-bubble message-user">
                    <div className="message-role">You</div>
                    <div className="message-content">{msg.content}</div>
                  </div>
                );
              }

              const isSelected = selectedMessage?.id === msg.id;
              return (
                <div
                  key={msg.id}
                  className={`message-bubble message-assistant ${isSelected ? "selected" : ""}`}
                  onClick={() => {
                    setSelectedMessageId(msg.id);
                    setSelectedCitationIndex(null);
                  }}
                >
                  <div className="message-role">
                    <span>Assistant</span>
                    {msg.streaming && (
                      <span className="badge badge-blue">
                        <span className="streaming-dot" aria-hidden="true" />
                        Streaming…
                      </span>
                    )}
                  </div>
                  <div className="message-content">
                    {msg.content
                      ? renderAssistantContent(
                          msg.content,
                          isSelected ? selectedCitationIndex : null,
                          (citeIdx) => {
                            setSelectedMessageId(msg.id);
                            setSelectedCitationIndex(citeIdx);
                            setInspectorTab("sources");
                          },
                        )
                      : msg.streaming
                        ? "Retrieving sources and redacting PII…"
                        : msg.error
                          ? "Response interrupted."
                          : ""}
                  </div>

                  <div className="message-footer">
                    <div className="chip-row">
                      {msg.piiRedaction && (
                        <button
                          type="button"
                          className={`badge ${
                            msg.piiRedaction.total_redactions > 0 ? "badge-teal" : "badge-neutral"
                          }`}
                          style={{ cursor: "pointer" }}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedMessageId(msg.id);
                            setInspectorTab("pii");
                          }}
                        >
                          {msg.piiRedaction.total_redactions} PII redacted
                        </button>
                      )}
                      {msg.citations && msg.citations.length > 0 && (
                        <span className="badge badge-neutral">
                          {msg.citations.length} source{msg.citations.length === 1 ? "" : "s"}
                        </span>
                      )}
                    </div>
                    {msg.timings && msg.usage && (
                      <span className="mono">
                        Ret {msg.timings.retrieval_ms.toFixed(0)}ms · PII{" "}
                        {msg.timings.pii_ms.toFixed(0)}ms · LLM {msg.timings.llm_ms.toFixed(0)}ms ·{" "}
                        {msg.usage.prompt_tokens + msg.usage.completion_tokens} tok · $
                        {msg.usage.estimated_cost_usd.toFixed(5)}
                      </span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>

        <form className="composer" onSubmit={handleSubmit}>
          <textarea
            className="composer-input"
            aria-label="Ask a question"
            placeholder="Ask a question about your uploaded policies or manuals…"
            value={input}
            rows={2}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void submitPrompt(input);
              }
            }}
          />
          {isStreaming ? (
            <button type="button" className="btn btn-danger" onClick={handleStop}>
              Stop
            </button>
          ) : (
            <button type="submit" className="btn btn-primary" disabled={!input.trim()}>
              Send
            </button>
          )}
        </form>
      </section>

      <InspectorPanel
        activeTab={inspectorTab}
        onSelectTab={setInspectorTab}
        citations={selectedMessage?.citations ?? []}
        selectedCitationIndex={selectedCitationIndex}
        onSelectCitation={(index) => setSelectedCitationIndex(index)}
        piiSummary={selectedMessage?.piiRedaction ?? null}
      />
    </div>
  );
}
