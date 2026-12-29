import { useEffect, useMemo, useState, type DragEvent } from "react";
import { BookOpen, Eye, FileText, Loader2, Search, Trash2, Upload, X } from "lucide-react";
import { api } from "../api";
import type { DocumentChunk, DocumentInfo } from "../types";
import { Alert, type AlertVariant } from "./ui/Alert";
import { Badge } from "./ui/Badge";
import { Button } from "./ui/Button";
import { ConfirmDialog } from "./ui/ConfirmDialog";
import { EmptyState } from "./ui/EmptyState";

interface CorpusManagerProps {
  onCorpusUpdated?: () => void;
  onNotify?: (text: string, variant?: AlertVariant) => void;
}

export function CorpusManager({ onCorpusUpdated, onNotify }: CorpusManagerProps) {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  const [selectedDoc, setSelectedDoc] = useState<DocumentInfo | null>(null);
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [chunkSearch, setChunkSearch] = useState("");

  const [pendingDelete, setPendingDelete] = useState<DocumentInfo | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadDocs = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.listDocuments();
      setDocs(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load indexed documents.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  useEffect(() => {
    if (!selectedDoc) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelectedDoc(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selectedDoc]);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const uploaded = await api.uploadDocument(file);
      await loadDocs();
      onCorpusUpdated?.();
      onNotify?.(
        `Indexed "${uploaded.title}" (${uploaded.chunk_count} chunks).`,
        "success"
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Document upload failed.";
      setError(msg);
      onNotify?.(msg, "error");
    } finally {
      setUploading(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    handleUpload(file);
  };

  const confirmDelete = async () => {
    if (!pendingDelete) return;
    setDeleting(true);
    setError(null);
    try {
      const target = pendingDelete;
      await api.deleteDocument(target.doc_id);
      if (selectedDoc?.doc_id === target.doc_id) {
        setSelectedDoc(null);
        setChunks([]);
      }
      setPendingDelete(null);
      await loadDocs();
      onCorpusUpdated?.();
      onNotify?.(`Removed "${target.title}" from the corpus.`, "info");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove document.");
    } finally {
      setDeleting(false);
    }
  };

  const inspectChunks = async (doc: DocumentInfo) => {
    setSelectedDoc(doc);
    setChunkSearch("");
    setLoadingChunks(true);
    try {
      const data = await api.getDocumentChunks(doc.doc_id);
      setChunks(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load document chunks.");
    } finally {
      setLoadingChunks(false);
    }
  };

  const totals = useMemo(
    () => ({
      docs: docs.length,
      chunks: docs.reduce((s, d) => s + d.chunk_count, 0),
      words: docs.reduce((s, d) => s + d.total_words, 0),
    }),
    [docs]
  );

  const filteredDocs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return docs;
    return docs.filter(
      (d) =>
        d.title.toLowerCase().includes(q) ||
        d.source_filename.toLowerCase().includes(q) ||
        d.preview.toLowerCase().includes(q)
    );
  }, [docs, searchQuery]);

  const filteredChunks = useMemo(() => {
    const q = chunkSearch.trim().toLowerCase();
    if (!q) return chunks;
    return chunks.filter(
      (c) =>
        c.text.toLowerCase().includes(q) ||
        c.section.toLowerCase().includes(q) ||
        c.chunk_id.toLowerCase().includes(q)
    );
  }, [chunks, chunkSearch]);

  return (
    <div className="vc-enter space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-hairline pb-5">
        <div>
          <h1 className="font-serif text-[26px] font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
            Corpus Library
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-ink-secondary">
            Manage indexed source documents and inspect how structure-aware chunking splits
            sections for retrieval and claim grounding.
          </p>
        </div>

        {/* Summary Stats */}
        <dl className="tabular-nums flex items-center gap-6">
          <div>
            <dt className="text-[11px] font-medium uppercase tracking-wide text-ink-muted">
              Documents
            </dt>
            <dd className="font-mono text-lg font-medium text-ink">{totals.docs}</dd>
          </div>
          <div>
            <dt className="text-[11px] font-medium uppercase tracking-wide text-ink-muted">
              Chunks
            </dt>
            <dd className="font-mono text-lg font-medium text-ink">{totals.chunks}</dd>
          </div>
          <div>
            <dt className="text-[11px] font-medium uppercase tracking-wide text-ink-muted">
              Words
            </dt>
            <dd className="font-mono text-lg font-medium text-ink">
              {totals.words.toLocaleString()}
            </dd>
          </div>
        </dl>
      </div>

      {/* Drag-and-Drop Upload Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`flex flex-col items-center justify-between gap-4 rounded-lg border border-dashed px-5 py-5 transition-colors sm:flex-row ${
          isDragging
            ? "border-accent bg-accent-tint"
            : "border-hairline-strong bg-surface"
        }`}
      >
        <div className="flex items-start gap-3.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-hairline bg-subtle text-accent">
            {uploading ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Upload className="h-4 w-4" aria-hidden="true" />
            )}
          </div>
          <div>
            <h2 className="text-sm font-semibold text-ink">
              {isDragging ? "Drop file to index" : "Ingest a new document"}
            </h2>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Drag and drop a file here or browse. Supports{" "}
              <code className="font-mono text-[11px] text-ink">.md</code> and{" "}
              <code className="font-mono text-[11px] text-ink">.txt</code> on the edge
              deployment (plus <code className="font-mono text-[11px] text-ink">.pdf</code> on
              the local FastAPI server).
            </p>
          </div>
        </div>

        <label className="inline-flex h-9 shrink-0 cursor-pointer items-center justify-center gap-2 rounded-md border border-hairline-strong bg-canvas px-4 text-xs font-medium text-ink transition-colors hover:bg-subtle">
          <span>{uploading ? "Indexing..." : "Choose file"}</span>
          <input
            type="file"
            accept=".pdf,.md,.markdown,.txt"
            disabled={uploading}
            onChange={(e) => {
              const file = e.target.files?.[0];
              handleUpload(file);
              e.target.value = "";
            }}
            className="sr-only"
          />
        </label>
      </div>

      {error && (
        <Alert variant="error" onDismiss={() => setError(null)}>
          {error}
        </Alert>
      )}

      {/* Search Filter */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative w-full max-w-sm">
          <Search
            className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-muted"
            aria-hidden="true"
          />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter documents by title or filename..."
            aria-label="Filter documents"
            className="h-9 w-full rounded-md border border-hairline-strong bg-surface pl-8 pr-3 text-xs text-ink placeholder:text-ink-muted focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/15"
          />
        </div>
        <span className="tabular-nums text-xs text-ink-muted">
          Showing {filteredDocs.length} of {docs.length} documents
        </span>
      </div>

      {/* Document Table / Mobile Cards */}
      {loading ? (
        <div className="flex items-center justify-center rounded-lg border border-hairline bg-surface py-14 text-sm text-ink-secondary">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
          Loading corpus index...
        </div>
      ) : filteredDocs.length === 0 ? (
        <EmptyState
          icon={<BookOpen className="h-5 w-5" aria-hidden="true" />}
          title={docs.length === 0 ? "Your corpus is empty" : "No matching documents"}
          description={
            docs.length === 0
              ? "Upload a markdown, text, or PDF document above to start indexing."
              : `No documents matched "${searchQuery}". Try clearing the search filter.`
          }
          actions={
            searchQuery ? (
              <Button variant="secondary" size="sm" onClick={() => setSearchQuery("")}>
                Clear filter
              </Button>
            ) : undefined
          }
        />
      ) : (
        <>
          {/* Desktop Table */}
          <div className="hidden overflow-hidden rounded-lg border border-hairline bg-surface shadow-card md:block">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-hairline bg-subtle text-[11px] font-semibold uppercase tracking-[0.05em] text-ink-secondary">
                  <th className="py-2.5 pl-5 pr-3">Document</th>
                  <th className="py-2.5 px-3">File</th>
                  <th className="py-2.5 px-3 text-right">Chunks</th>
                  <th className="py-2.5 px-3 text-right">Words</th>
                  <th className="py-2.5 pl-3 pr-5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {filteredDocs.map((doc) => {
                  const isSelected = selectedDoc?.doc_id === doc.doc_id;
                  return (
                    <tr
                      key={doc.doc_id}
                      className={`transition-colors ${
                        isSelected ? "bg-accent-tint/50" : "hover:bg-canvas"
                      }`}
                    >
                      <td className="py-3.5 pl-5 pr-3">
                        <div className="flex items-start gap-2.5">
                          <FileText
                            className="mt-0.5 h-4 w-4 shrink-0 text-accent"
                            aria-hidden="true"
                          />
                          <div className="min-w-0">
                            <div className="font-medium text-ink">{doc.title}</div>
                            <p className="mt-0.5 line-clamp-1 max-w-md text-xs text-ink-muted">
                              {doc.preview}
                            </p>
                          </div>
                        </div>
                      </td>
                      <td className="py-3.5 px-3 font-mono text-xs text-ink-secondary">
                        {doc.source_filename}
                      </td>
                      <td className="tabular-nums py-3.5 px-3 text-right font-mono text-xs text-ink">
                        {doc.chunk_count}
                      </td>
                      <td className="tabular-nums py-3.5 px-3 text-right font-mono text-xs text-ink-secondary">
                        {doc.total_words.toLocaleString()}
                      </td>
                      <td className="py-3.5 pl-3 pr-5">
                        <div className="flex items-center justify-end gap-1.5">
                          <Button
                            variant="secondary"
                            size="sm"
                            leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
                            onClick={() => inspectChunks(doc)}
                          >
                            Chunks
                          </Button>
                          <Button
                            variant="ghost"
                            size="sm"
                            aria-label={`Delete ${doc.title}`}
                            onClick={() => setPendingDelete(doc)}
                            className="text-ink-muted hover:bg-contradicted-tint hover:text-contradicted"
                          >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Mobile Card List */}
          <div className="space-y-3 md:hidden">
            {filteredDocs.map((doc) => (
              <div
                key={doc.doc_id}
                className="rounded-lg border border-hairline bg-surface p-4 shadow-card"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h3 className="text-sm font-semibold text-ink">{doc.title}</h3>
                    <p className="mt-0.5 truncate font-mono text-[11px] text-ink-muted">
                      {doc.source_filename}
                    </p>
                  </div>
                </div>
                <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-ink-secondary">
                  {doc.preview}
                </p>
                <div className="mt-3 flex items-center justify-between border-t border-hairline pt-3">
                  <span className="tabular-nums font-mono text-[11px] text-ink-muted">
                    {doc.chunk_count} chunks &middot; {doc.total_words}w
                  </span>
                  <div className="flex items-center gap-1.5">
                    <Button
                      variant="secondary"
                      size="sm"
                      leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
                      onClick={() => inspectChunks(doc)}
                    >
                      Chunks
                    </Button>
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-label={`Delete ${doc.title}`}
                      onClick={() => setPendingDelete(doc)}
                      className="text-ink-muted hover:bg-contradicted-tint hover:text-contradicted"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </Button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {/* Chunk Inspector Panel */}
      {selectedDoc && (
        <section
          aria-labelledby="chunk-inspector-title"
          className="vc-enter rounded-lg border border-accent-border bg-surface shadow-card"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-4">
            <div className="min-w-0">
              <h2
                id="chunk-inspector-title"
                className="font-serif text-lg font-semibold text-ink"
              >
                {selectedDoc.title}
              </h2>
              <p className="font-mono text-xs text-ink-muted">
                doc_id: {selectedDoc.doc_id} &middot; {chunks.length} chunks
              </p>
            </div>
            <div className="flex items-center gap-2">
              <input
                type="search"
                value={chunkSearch}
                onChange={(e) => setChunkSearch(e.target.value)}
                placeholder="Search chunks..."
                aria-label="Search within document chunks"
                className="h-8 w-44 rounded-md border border-hairline-strong bg-canvas px-2.5 text-xs text-ink placeholder:text-ink-muted focus:border-accent focus:bg-surface focus:outline-none"
              />
              <Button
                variant="ghost"
                size="sm"
                aria-label="Close chunk inspector"
                onClick={() => setSelectedDoc(null)}
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </Button>
            </div>
          </div>

          {loadingChunks ? (
            <div className="py-10 text-center text-xs text-ink-secondary">
              Loading chunks...
            </div>
          ) : filteredChunks.length === 0 ? (
            <div className="py-8 text-center text-xs text-ink-muted">
              No chunks match &ldquo;{chunkSearch}&rdquo;.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 p-5 md:grid-cols-2">
              {filteredChunks.map((c) => (
                <article
                  key={c.chunk_id}
                  className="rounded-md border border-hairline bg-canvas p-3.5"
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-[11px] font-medium text-accent">
                      {c.chunk_id}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <Badge variant="neutral">{c.section}</Badge>
                      <span className="tabular-nums font-mono text-[10px] text-ink-muted">
                        {c.word_count}w
                      </span>
                    </div>
                  </div>
                  <p className="text-xs leading-relaxed text-ink-secondary">{c.text}</p>
                </article>
              ))}
            </div>
          )}
        </section>
      )}

      <ConfirmDialog
        open={Boolean(pendingDelete)}
        title="Remove document from corpus?"
        description={
          pendingDelete
            ? `"${pendingDelete.title}" (${pendingDelete.chunk_count} chunks) will be removed from the search index and will no longer be cited in answers.`
            : ""
        }
        confirmLabel="Remove document"
        danger
        busy={deleting}
        onConfirm={confirmDelete}
        onCancel={() => setPendingDelete(null)}
      />
    </div>
  );
}
