import { useCallback, useEffect, useState } from "react";
import { fetchPiiAudit, fetchQueryTraces } from "../api/client";
import type { PiiAuditSummaryResponse, QueryTraceItem } from "../api/types";

export function AuditView() {
  const [piiAudit, setPiiAudit] = useState<PiiAuditSummaryResponse | null>(null);
  const [traces, setTraces] = useState<QueryTraceItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [piiRes, traceRes] = await Promise.all([fetchPiiAudit(50), fetchQueryTraces(50)]);
      setPiiAudit(piiRes);
      setTraces(traceRes.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load audit logs and traces.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const totalRedactions = Object.values(piiAudit?.totals_by_entity_type ?? {}).reduce(
    (sum, value) => sum + value,
    0,
  );
  const avgLatencyMs =
    traces.length > 0 ? traces.reduce((sum, item) => sum + item.total_ms, 0) / traces.length : 0;
  const totalCostUsd = traces.reduce((sum, item) => sum + item.estimated_cost_usd, 0);

  return (
    <div className="stack">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span className="muted">GDPR compliance telemetry (zero raw PII stored in database)</span>
        <button type="button" className="btn btn-sm" onClick={() => void loadData()} disabled={loading}>
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      {error && (
        <div className="banner banner-error" role="alert">
          <span>{error}</span>
        </div>
      )}

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Total PII Redactions</div>
          <div className="kpi-value">{totalRedactions}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Logged Query Traces</div>
          <div className="kpi-value">{traces.length}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Total Latency</div>
          <div className="kpi-value">{avgLatencyMs.toFixed(0)} ms</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Estimated LLM Cost</div>
          <div className="kpi-value">${totalCostUsd.toFixed(5)}</div>
        </div>
      </div>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Recent PII Redaction Audit Log (Metadata Only)</h2>
          <div className="chip-row">
            {Object.entries(piiAudit?.totals_by_entity_type ?? {}).map(([entityType, count]) => (
              <span key={entityType} className="badge badge-teal">
                {entityType}: {count}
              </span>
            ))}
          </div>
        </div>
        <div className="table-wrap">
          {!piiAudit || piiAudit.items.length === 0 ? (
            <div className="card-body">
              <p className="muted">No PII redactions recorded yet.</p>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Request ID</th>
                  <th>Direction</th>
                  <th>Entity Type</th>
                  <th>Count</th>
                  <th>Privacy Mode</th>
                  <th>Provider</th>
                </tr>
              </thead>
              <tbody>
                {piiAudit.items.map((item) => (
                  <tr key={item.id}>
                    <td className="mono">{new Date(item.created_at).toLocaleString()}</td>
                    <td className="mono">{item.request_id.slice(0, 12)}</td>
                    <td>{item.direction}</td>
                    <td>
                      <span className="badge badge-teal">{item.entity_type}</span>
                    </td>
                    <td className="mono">{item.redaction_count}</td>
                    <td>{item.privacy_mode}</td>
                    <td>{item.provider}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Recent RAG Query Traces</h2>
        </div>
        <div className="table-wrap">
          {traces.length === 0 ? (
            <div className="card-body">
              <p className="muted">No query traces recorded yet.</p>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Request ID</th>
                  <th>Provider / Model</th>
                  <th>Status</th>
                  <th>Tokens</th>
                  <th>Latency (Ret / PII / LLM / Total)</th>
                  <th>Cost</th>
                  <th>Citations</th>
                </tr>
              </thead>
              <tbody>
                {traces.map((trace) => (
                  <tr key={trace.id}>
                    <td className="mono">{new Date(trace.created_at).toLocaleString()}</td>
                    <td className="mono">{trace.request_id.slice(0, 12)}</td>
                    <td className="mono">
                      {trace.llm_provider} / {trace.model_name}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          trace.status === "ok" ? "badge-emerald" : "badge-rose"
                        }`}
                      >
                        {trace.status}
                      </span>
                    </td>
                    <td className="mono">
                      {trace.prompt_tokens} / {trace.completion_tokens}
                    </td>
                    <td className="mono">
                      {trace.retrieval_ms.toFixed(0)} / {trace.pii_ms.toFixed(0)} /{" "}
                      {trace.llm_ms.toFixed(0)} / {trace.total_ms.toFixed(0)} ms
                    </td>
                    <td className="mono">${trace.estimated_cost_usd.toFixed(5)}</td>
                    <td className="mono">{trace.citation_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
}
