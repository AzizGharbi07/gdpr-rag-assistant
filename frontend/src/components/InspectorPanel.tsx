import type { CitationItem, PiiRedactionSummary } from "../api/types";

export type InspectorTab = "sources" | "pii";

interface InspectorPanelProps {
  activeTab: InspectorTab;
  onSelectTab: (tab: InspectorTab) => void;
  citations: CitationItem[];
  selectedCitationIndex: number | null;
  onSelectCitation: (index: number) => void;
  piiSummary: PiiRedactionSummary | null;
}

export function renderWithPiiBadges(text: string) {
  const parts = text.split(/(<[A-Z_]+_\d+>)/g);
  return parts.map((part, idx) =>
    /^<[A-Z_]+_\d+>$/.test(part) ? (
      <span key={idx} className="pii-pill">
        {part}
      </span>
    ) : (
      <span key={idx}>{part}</span>
    ),
  );
}

export function InspectorPanel({
  activeTab,
  onSelectTab,
  citations,
  selectedCitationIndex,
  onSelectCitation,
  piiSummary,
}: InspectorPanelProps) {
  return (
    <aside className="card inspector-card" aria-label="Evidence and privacy inspector">
      <div className="card-header">
        <div className="subtabs">
          <button
            type="button"
            className={`subtab ${activeTab === "sources" ? "active" : ""}`}
            onClick={() => onSelectTab("sources")}
          >
            Sources ({citations.length})
          </button>
          <button
            type="button"
            className={`subtab ${activeTab === "pii" ? "active" : ""}`}
            onClick={() => onSelectTab("pii")}
          >
            PII Shield ({piiSummary?.total_redactions ?? 0})
          </button>
        </div>
      </div>

      <div className="inspector-body">
        {activeTab === "sources" ? (
          citations.length === 0 ? (
            <p className="muted">
              Ask a question to inspect retrieved source chunks, RRF scores, and match provenance.
            </p>
          ) : (
            citations.map((citation) => {
              const isHighlighted = selectedCitationIndex === citation.index;
              return (
                <article
                  key={citation.chunk_id}
                  data-testid={`citation-card-${citation.index}`}
                  data-highlighted={isHighlighted ? "true" : "false"}
                  className={`citation-card ${isHighlighted ? "highlighted" : ""}`}
                  onClick={() => onSelectCitation(citation.index)}
                >
                  <div className="citation-card-head">
                    <span className="badge badge-blue">[{citation.index}] {citation.filename}</span>
                    <span className="badge badge-neutral">{citation.matched_by}</span>
                  </div>
                  <div className="citation-meta">
                    {citation.page_number !== null ? `Page ${citation.page_number} · ` : ""}
                    {citation.section_title ? `${citation.section_title} · ` : ""}
                    Chunk #{citation.chunk_index} · RRF {citation.rrf_score.toFixed(4)}
                  </div>
                  <div className="citation-excerpt">{renderWithPiiBadges(citation.excerpt)}</div>
                </article>
              );
            })
          )
        ) : !piiSummary ? (
          <p className="muted">
            Select an assistant response to inspect the GDPR redactions applied prior to LLM egress.
          </p>
        ) : (
          <div className="stack">
            <div className="pii-note">
              <strong>{piiSummary.applied ? "Redaction active" : "Redaction disabled"}</strong> ·{" "}
              Engine: <span className="mono">{piiSummary.engine_mode}</span>. Only entity types,
              offsets, and placeholder tags are recorded — never raw PII text.
            </div>

            {Object.keys(piiSummary.counts_by_type).length > 0 ? (
              <div className="chip-row">
                {Object.entries(piiSummary.counts_by_type).map(([entityType, count]) => (
                  <span key={entityType} className="badge badge-teal">
                    {entityType}: {count}
                  </span>
                ))}
              </div>
            ) : (
              <p className="muted">No personal data entities detected in this exchange.</p>
            )}

            {piiSummary.entities.length > 0 && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Placeholder</th>
                      <th>Entity</th>
                      <th>Score</th>
                      <th>Span</th>
                    </tr>
                  </thead>
                  <tbody>
                    {piiSummary.entities.map((span, idx) => (
                      <tr key={`${span.placeholder}-${idx}`}>
                        <td>
                          <span className="pii-pill">{span.placeholder}</span>
                        </td>
                        <td>{span.entity_type}</td>
                        <td className="mono">{span.score.toFixed(2)}</td>
                        <td className="mono">
                          {span.start}–{span.end}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
