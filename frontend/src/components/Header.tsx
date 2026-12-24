import type { HealthResponse, ReadinessResponse } from "../api/types";

export type AppTab = "chat" | "documents" | "pii" | "audit";

interface HeaderProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  health: HealthResponse | null;
  readiness: ReadinessResponse | null;
}

const TABS: Array<{ id: AppTab; label: string }> = [
  { id: "chat", label: "Chat & Citations" },
  { id: "documents", label: "Documents" },
  { id: "pii", label: "PII Redaction Lab" },
  { id: "audit", label: "Audit & Traces" },
];

export function Header({ activeTab, onSelectTab, health, readiness }: HeaderProps) {
  const isLocal = health?.privacy_mode === "local";
  const privacyLabel = health
    ? isLocal
      ? `100% Local · ${health.llm_provider}`
      : `External · PII Redacted (${health.llm_provider})`
    : "Connecting…";

  const readinessOk = readiness?.status === "ready";
  const readinessLabel = readiness
    ? readinessOk
      ? "DB + pgvector ready"
      : `Degraded${readiness.detail ? `: ${readiness.detail}` : ""}`
    : "Health pending";

  return (
    <header className="app-header">
      <div className="header-top">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            GR
          </div>
          <div>
            <h1 className="brand-title">GDPR-Aware Enterprise RAG Assistant</h1>
            <p className="brand-subtitle">
              Hybrid search, Presidio PII redaction, and verifiable source citations
            </p>
          </div>
        </div>

        <div className="status-group">
          {health && <span className="badge badge-neutral">v{health.version}</span>}
          <span
            className={`badge ${health ? (isLocal ? "badge-emerald" : "badge-amber") : "badge-neutral"}`}
          >
            <span className="status-dot" aria-hidden="true" />
            {privacyLabel}
          </span>
          <span
            className={`badge ${readiness ? (readinessOk ? "badge-blue" : "badge-rose") : "badge-neutral"}`}
          >
            <span className="status-dot" aria-hidden="true" />
            {readinessLabel}
          </span>
        </div>
      </div>

      <nav className="nav-tabs" aria-label="Primary navigation">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`nav-tab ${activeTab === tab.id ? "active" : ""}`}
            aria-current={activeTab === tab.id ? "page" : undefined}
            onClick={() => onSelectTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>
    </header>
  );
}
