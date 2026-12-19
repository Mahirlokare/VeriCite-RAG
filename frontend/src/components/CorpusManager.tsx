import { useEffect, useState } from "react";
import { FileText, Loader2, Trash2, Upload, Eye, X } from "lucide-react";
import { api } from "../api";
import type { DocumentChunk, DocumentInfo } from "../types";

interface CorpusManagerProps {
  onCorpusUpdated?: () => void;
}

export function CorpusManager({ onCorpusUpdated }: CorpusManagerProps) {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [selectedDoc, setSelectedDoc] = useState<DocumentInfo | null>(null);
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  const loadDocs = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.listDocuments();
      setDocs(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      await api.uploadDocument(file);
      await loadDocs();
      onCorpusUpdated?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId: string) => {
    setError(null);
    try {
      await api.deleteDocument(docId);
      if (selectedDoc?.doc_id === docId) {
        setSelectedDoc(null);
        setChunks([]);
      }
      await loadDocs();
      onCorpusUpdated?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  const inspectChunks = async (doc: DocumentInfo) => {
    setSelectedDoc(doc);
    setLoadingChunks(true);
    try {
      const data = await api.getDocumentChunks(doc.doc_id);
      setChunks(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load chunks");
    } finally {
      setLoadingChunks(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Upload Dropzone */}
      <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/50 p-6 text-center">
        <div className="mx-auto flex max-w-md flex-col items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-300">
            {uploading ? (
              <Loader2 className="h-6 w-6 animate-spin" />
            ) : (
              <Upload className="h-6 w-6" />
            )}
          </div>
          <div>
            <h3 className="text-sm font-semibold text-white">
              Ingest & Index New Document
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Supports <span className="font-mono text-slate-300">.pdf</span>,{" "}
              <span className="font-mono text-slate-300">.md</span>, and{" "}
              <span className="font-mono text-slate-300">.txt</span>. Automatically chunks by
              section/sentence boundaries and updates BM25 + Dense vector indices.
            </p>
          </div>
          <label className="cursor-pointer rounded-xl bg-slate-800 px-4 py-2 text-xs font-medium text-cyan-300 ring-1 ring-slate-700 transition hover:bg-slate-700">
            <span>{uploading ? "Indexing..." : "Choose File to Upload"}</span>
            <input
              type="file"
              accept=".pdf,.md,.markdown,.txt"
              disabled={uploading}
              onChange={(e) => {
                const file = e.target.files?.[0];
                handleUpload(file);
                e.target.value = "";
              }}
              className="hidden"
            />
          </label>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Document Cards */}
      {loading ? (
        <div className="flex items-center justify-center py-12 text-slate-400">
          <Loader2 className="mr-2 h-5 w-5 animate-spin" />
          Loading corpus...
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
          {docs.map((doc) => (
            <div
              key={doc.doc_id}
              className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-700"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <FileText className="h-4 w-4 shrink-0 text-emerald-400" />
                    <h4 className="line-clamp-2 text-sm font-semibold text-white">
                      {doc.title}
                    </h4>
                  </div>
                </div>
                <p className="mt-1 font-mono text-[11px] text-slate-400">
                  {doc.source_filename}
                </p>
                <p className="mt-3 line-clamp-3 text-xs leading-relaxed text-slate-300">
                  {doc.preview}
                </p>
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-slate-800 pt-3">
                <span className="text-[11px] text-slate-400">
                  {doc.chunk_count} chunks &middot; {doc.total_words} words
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => inspectChunks(doc)}
                    className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-cyan-300 hover:bg-slate-700"
                  >
                    <Eye className="h-3 w-3" />
                    Chunks
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDelete(doc.doc_id)}
                    title="Delete document"
                    className="rounded-lg bg-slate-800 p-1.5 text-rose-400 hover:bg-rose-500/20"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Chunk Inspector Drawer */}
      {selectedDoc && (
        <div className="rounded-2xl border border-cyan-500/30 bg-slate-900/80 p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Chunk Inspector: {selectedDoc.title}
              </h3>
              <p className="font-mono text-xs text-slate-400">
                doc_id: {selectedDoc.doc_id}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setSelectedDoc(null)}
              className="rounded-lg bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {loadingChunks ? (
            <div className="py-6 text-center text-xs text-slate-400">
              Loading chunks...
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {chunks.map((c) => (
                <div
                  key={c.chunk_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5"
                >
                  <div className="mb-1.5 flex items-center justify-between font-mono text-[11px]">
                    <span className="text-cyan-300">{c.chunk_id}</span>
                    <span className="text-slate-400">
                      {c.section} &middot; {c.word_count}w
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed text-slate-300">{c.text}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
