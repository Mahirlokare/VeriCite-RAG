import type {
  DocumentChunk,
  DocumentInfo,
  EvalSummary,
  HealthResponse,
  QueryHistoryItem,
  QueryRequest,
  QueryResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      if (body?.detail) {
        detail = String(body.detail);
      }
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),

  runQuery: (payload: QueryRequest) =>
    requestJson<QueryResponse>("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listDocuments: () => requestJson<DocumentInfo[]>("/api/documents"),

  getDocumentChunks: (docId: string) =>
    requestJson<DocumentChunk[]>(`/api/documents/${encodeURIComponent(docId)}/chunks`),

  uploadDocument: async (file: File): Promise<DocumentInfo> => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<DocumentInfo>("/api/documents/upload", {
      method: "POST",
      body: form,
    });
  },

  deleteDocument: (docId: string) =>
    requestJson<{ deleted_doc_id: string; chunks_removed: number }>(
      `/api/documents/${encodeURIComponent(docId)}`,
      { method: "DELETE" }
    ),

  getEvalResults: () => requestJson<EvalSummary | null>("/api/eval/results"),

  runLiveEval: () =>
    requestJson<EvalSummary>("/api/eval/run", {
      method: "POST",
    }),

  getHistory: () => requestJson<QueryHistoryItem[]>("/api/history"),
};
