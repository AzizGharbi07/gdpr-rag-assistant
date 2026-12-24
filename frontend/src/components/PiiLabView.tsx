import { useState } from "react";
import { redactPii } from "../api/client";
import type { PiiRedactResponse, SupportedLanguage } from "../api/types";
import { renderWithPiiBadges } from "./InspectorPanel";

const GERMAN_SAMPLE =
  "Ansprechpartner: Lukas Weber. Bitte informieren Sie Herr Max Mustermann unter " +
  "max.mustermann@example.de, Tel +49 6151 123456 oder 0171 9876543, " +
  "IBAN DE89 3704 0044 0532 0130 00, Steuer-ID: 12345678901.";

const ENGLISH_SAMPLE =
  "Contact: Sarah Connor. Please escalate Mr. John Miller at john.miller@example.com " +
  "or +49 69 98765432 regarding payout account DE89 3704 0044 0532 0130 00.";

export function PiiLabView() {
  const [text, setText] = useState("");
  const [language, setLanguage] = useState<SupportedLanguage>("de");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PiiRedactResponse | null>(null);

  async function handleRun() {
    if (!text.trim() || loading) {
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const response = await redactPii(text, language);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "PII redaction preview failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">PII Redaction Lab (Nothing Persisted)</h2>
          <div className="controls-bar">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setLanguage("de");
                setText(GERMAN_SAMPLE);
                setResult(null);
              }}
            >
              German Policy Sample
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setLanguage("en");
                setText(ENGLISH_SAMPLE);
                setResult(null);
              }}
            >
              English HR Sample
            </button>
            <select
              className="control-select"
              aria-label="Redaction language"
              value={language}
              onChange={(e) => setLanguage(e.target.value as SupportedLanguage)}
            >
              <option value="de">Deutsch (DE)</option>
              <option value="en">English (EN)</option>
            </select>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={!text.trim() || loading}
              onClick={() => void handleRun()}
            >
              {loading ? "Analyzing…" : "Run Redaction"}
            </button>
          </div>
        </div>

        <div className="card-body stack">
          {error && (
            <div className="banner banner-error" role="alert">
              <span>{error}</span>
            </div>
          )}

          <div className="two-col">
            <div>
              <label className="control-label" htmlFor="pii-input" style={{ marginBottom: 6 }}>
                Original Input
              </label>
              <textarea
                id="pii-input"
                className="text-area"
                placeholder="Paste German or English text containing IBANs, emails, phone numbers, tax IDs, or names…"
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
            </div>

            <div>
              <div className="control-label" style={{ marginBottom: 6 }}>
                Redacted Output (Safe for LLM Egress)
              </div>
              <div className="preview-box" data-testid="redacted-output">
                {result ? (
                  renderWithPiiBadges(result.redacted_text)
                ) : (
                  <span className="muted">Run redaction to preview anonymized output.</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {result && (
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              Detection Summary ({result.total_redactions} redaction
              {result.total_redactions === 1 ? "" : "s"})
            </h2>
            <span className="mono muted">
              Engine: {result.engine_mode} · {result.duration_ms.toFixed(2)}ms
            </span>
          </div>
          <div className="card-body stack">
            <div className="chip-row">
              {Object.entries(result.counts_by_type).map(([entityType, count]) => (
                <span key={entityType} className="badge badge-teal">
                  {entityType}: {count}
                </span>
              ))}
            </div>

            {result.entities.length > 0 && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Placeholder</th>
                      <th>Entity Type</th>
                      <th>Confidence</th>
                      <th>Offsets</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.entities.map((span, idx) => (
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
        </section>
      )}
    </div>
  );
}
