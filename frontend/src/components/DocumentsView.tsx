import { useState, type FormEvent } from "react";
import { deleteDocument, uploadDocument } from "../api/client";
import type { DocumentSummary, SupportedLanguage } from "../api/types";

interface DocumentsViewProps {
  documents: DocumentSummary[];
  loading: boolean;
  onRefresh: () => Promise<void>;
}

export function DocumentsView({ documents, loading, onRefresh }: DocumentsViewProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [language, setLanguage] = useState<SupportedLanguage>("de");
  const [forceReindex, setForceReindex] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "success" | "info" | "error"; text: string } | null>(
    null,
  );

  async function handleUpload(event: FormEvent) {
    event.preventDefault();
    if (!selectedFile || uploading) {
      return;
    }

    setUploading(true);
    setFeedback(null);
    try {
      const result = await uploadDocument(selectedFile, language, forceReindex);
      if (result.deduplicated) {
        setFeedback({
          kind: "info",
          text: `'${result.filename}' was already indexed (SHA-256 deduplicated, ${result.chunk_count} chunks).`,
        });
      } else {
        setFeedback({
          kind: "success",
          text: `Indexed '${result.filename}' (${result.chunk_count} chunks, status: ${result.status}).`,
        });
      }
      setSelectedFile(null);
      await onRefresh();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Upload failed.",
      });
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(doc: DocumentSummary) {
    setDeletingId(doc.id);
    setFeedback(null);
    try {
      await deleteDocument(doc.id);
      setFeedback({ kind: "success", text: `Deleted '${doc.filename}' and its chunks.` });
      await onRefresh();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Delete failed.",
      });
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Upload Enterprise Document</h2>
          <span className="muted">Accepted: .pdf, .md, .markdown, .txt (SHA-256 idempotent)</span>
        </div>
        <div className="card-body">
          {feedback && (
            <div
              className={`banner ${
                feedback.kind === "error"
                  ? "banner-error"
                  : feedback.kind === "info"
                    ? "banner-info"
                    : "banner-success"
              }`}
              role="status"
            >
              <span>{feedback.text}</span>
            </div>
          )}

          <form className="upload-row" onSubmit={handleUpload}>
            <input
              type="file"
              accept=".pdf,.md,.markdown,.txt"
              aria-label="Choose document file"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            />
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
              <input
                type="checkbox"
                checked={forceReindex}
                onChange={(e) => setForceReindex(e.target.checked)}
              />
              Force re-index
            </label>
            <button type="submit" className="btn btn-primary" disabled={!selectedFile || uploading}>
              {uploading ? "Indexing…" : "Upload & Index"}
            </button>
          </form>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Indexed Documents ({documents.length})</h2>
          <button type="button" className="btn btn-sm" onClick={() => void onRefresh()} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>
        <div className="table-wrap">
          {documents.length === 0 ? (
            <div className="card-body">
              <p className="muted">No documents indexed yet. Upload a PDF, Markdown, or text file above.</p>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Lang</th>
                  <th>Chunks</th>
                  <th>Status</th>
                  <th>SHA-256</th>
                  <th>Created</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.id}>
                    <td>
                      <strong>{doc.filename}</strong>
                    </td>
                    <td>{doc.language.toUpperCase()}</td>
                    <td className="mono">{doc.chunk_count}</td>
                    <td>
                      <span className="badge badge-emerald">{doc.status}</span>
                    </td>
                    <td className="mono">{doc.sha256_hash.slice(0, 12)}…</td>
                    <td className="mono">{new Date(doc.created_at).toLocaleString()}</td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        disabled={deletingId === doc.id}
                        onClick={() => void handleDelete(doc)}
                      >
                        {deletingId === doc.id ? "Deleting…" : "Delete"}
                      </button>
                    </td>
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
