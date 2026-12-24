import { useCallback, useEffect, useState } from "react";
import { fetchHealth, fetchReadiness, listDocuments } from "./api/client";
import type { DocumentSummary, HealthResponse, ReadinessResponse } from "./api/types";
import { AuditView } from "./components/AuditView";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { DocumentsView } from "./components/DocumentsView";
import { Header, type AppTab } from "./components/Header";
import { PiiLabView } from "./components/PiiLabView";

export function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("chat");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [offlineError, setOfflineError] = useState<string | null>(null);

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true);
    try {
      const response = await listDocuments(100, 0);
      setDocuments(response.items);
    } catch {
      // Surface backend connectivity errors via the main health check banner.
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function bootstrap() {
      try {
        const [healthRes, readyRes] = await Promise.all([fetchHealth(), fetchReadiness()]);
        if (!active) {
          return;
        }
        setHealth(healthRes);
        setReadiness(readyRes);
        setOfflineError(null);
      } catch (err) {
        if (!active) {
          return;
        }
        setOfflineError(
          err instanceof Error
            ? `Backend API unavailable: ${err.message}`
            : "Backend API unavailable.",
        );
      }
      if (active) {
        await refreshDocuments();
      }
    }
    void bootstrap();
    return () => {
      active = false;
    };
  }, [refreshDocuments]);

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        readiness={readiness}
      />

      <main className="app-main">
        {offlineError && (
          <div className="banner banner-error" role="alert">
            <span>
              {offlineError} — start the FastAPI stack with{" "}
              <span className="mono">docker compose up --build</span> or run uvicorn on port 8000.
            </span>
          </div>
        )}

        {activeTab === "chat" && <ChatWorkspace documents={documents} />}
        {activeTab === "documents" && (
          <DocumentsView
            documents={documents}
            loading={docsLoading}
            onRefresh={refreshDocuments}
          />
        )}
        {activeTab === "pii" && <PiiLabView />}
        {activeTab === "audit" && <AuditView />}
      </main>
    </div>
  );
}
export default App;
