import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Eye,
  Flame,
  Loader2,
  Search,
  Shield,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type {
  ClaimVerdict,
  ClaimVerification,
  LLMBackend,
  QueryResponse,
  RetrievalMode,
} from "../types";

interface QueryWorkspaceProps {
  onQueryCompleted?: () => void;
}

const EXAMPLE_QUERIES: { label: string; tag: string; query: string }[] = [
  {
    label: "EU AI Act Fines",
    tag: "Numeric",
    query:
      "What is the maximum administrative fine for violating prohibited AI practices under Article 5 of the EU AI Act?",
  },
  {
    label: "Sepsis Shock Targets",
    tag: "Clinical",
    query:
      "What is the recommended initial Mean Arterial Pressure target, first-line vasopressor, and 3-hour fluid volume for septic shock?",
  },
  {
    label: "HIPAA & EU AI Governance",
    tag: "Cross-Doc",
    query:
      "Compare the risk-governance duties across EU AI Act high-risk AI and HIPAA Security Rule risk analyses.",
  },
  {
    label: "FAA Drone Battery Limit",
    tag: "Unanswerable",
    query:
      "What are the exact FAA Part 107 battery weight limits for commercial drone package delivery in urban airspace?",
  },
];

const MODE_LABELS: { id: RetrievalMode; label: string; desc: string }[] = [
  { id: "bm25", label: "BM25", desc: "Sparse lexical" },
  { id: "dense", label: "Dense", desc: "Vector cosine" },
  { id: "hybrid", label: "Hybrid RRF", desc: "BM25 + Dense" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank", desc: "Full 2-stage" },
];

function verdictStyles(verdict: ClaimVerdict) {
  switch (verdict) {
    case "SUPPORTED":
      return {
        badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
        highlight: "bg-emerald-500/10 border-b-2 border-emerald-400/60 text-slate-100",
        icon: CheckCircle2,
      };
    case "CONTRADICTED":
      return {
        badge: "bg-rose-500/15 text-rose-300 border-rose-500/30",
        highlight: "bg-rose-500/15 border-b-2 border-rose-400/70 text-rose-100",
        icon: XCircle,
      };
    default:
      return {
        badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
        highlight: "bg-amber-500/10 border-b-2 border-amber-400/60 text-amber-100",
        icon: AlertTriangle,
      };
  }
}

export function QueryWorkspace({ onQueryCompleted }: QueryWorkspaceProps) {
  const [query, setQuery] = useState(EXAMPLE_QUERIES[1].query);
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [llmBackend, setLlmBackend] = useState<LLMBackend>("extractive");
  const [enableGuardrail, setEnableGuardrail] = useState(true);
  const [injectHallucination, setInjectHallucination] = useState(false);
  const [showRawAnswer, setShowRawAnswer] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [activeChunkId, setActiveChunkId] = useState<string | null>(null);

  const handleSubmit = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    setActiveChunkId(null);
    try {
      const resp = await api.runQuery({
        query: q,
        retrieval_mode: mode,
        top_k: 5,
        enable_guardrail: enableGuardrail,
        llm_backend: llmBackend,
        inject_hallucination: injectHallucination,
      });
      setResult(resp);
      setShowRawAnswer(false);
      onQueryCompleted?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run query");
    } finally {
      setLoading(false);
    }
  };

  const focusEvidenceByCitation = (citeOneBased: number, claimsChunkId?: string | null) => {
    if (result && citeOneBased >= 1 && citeOneBased <= result.evidence.length) {
      setActiveChunkId(result.evidence[citeOneBased - 1].chunk.chunk_id);
      return;
    }
    if (claimsChunkId) {
      setActiveChunkId(claimsChunkId);
    }
  };

  const displayedFaithfulness = result
    ? showRawAnswer
      ? result.raw_faithfulness
      : result.guarded_faithfulness
    : 0;

  return (
    <div className="space-y-6">
      {/* Query Bar + Controls */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-xl">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSubmit();
          }}
          className="space-y-4"
        >
          <div className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3.5 top-3.5 h-5 w-5 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a verifiable question over your indexed corpus..."
                className="w-full rounded-xl border border-slate-700 bg-slate-950/90 py-3 pl-11 pr-4 text-sm text-white placeholder-slate-500 focus:border-emerald-500 focus:outline-none focus:ring-1 focus:ring-emerald-500"
              />
            </div>
            <button
              type="submit"
              disabled={loading || query.trim().length < 2}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 to-cyan-500 px-6 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Verifying...</span>
                </>
              ) : (
                <>
                  <Shield className="h-4 w-4" />
                  <span>Retrieve & Verify</span>
                </>
              )}
            </button>
          </div>

          {/* Example Pills */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-slate-400">Presets:</span>
            {EXAMPLE_QUERIES.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => {
                  setQuery(ex.query);
                  handleSubmit(ex.query);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1 text-xs text-slate-300 transition hover:border-emerald-500/40 hover:text-emerald-300"
              >
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-cyan-300">
                  {ex.tag}
                </span>
                <span>{ex.label}</span>
              </button>
            ))}
          </div>

          {/* Pipeline Control Strip */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800/80 pt-4">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs font-medium text-slate-400">Retriever:</span>
              {MODE_LABELS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMode(m.id)}
                  title={m.desc}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                    mode === m.id
                      ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                      : "bg-slate-950/60 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <label className="flex items-center gap-2 text-xs text-slate-300">
                <span className="text-slate-400">Generator:</span>
                <select
                  value={llmBackend}
                  onChange={(e) => setLlmBackend(e.target.value as LLMBackend)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
                >
                  <option value="extractive">Extractive (Built-in)</option>
                  <option value="ollama">Ollama (Local LLM)</option>
                  <option value="openai">OpenAI</option>
                  <option value="gemini">Gemini</option>
                </select>
              </label>

              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={enableGuardrail}
                  onChange={(e) => setEnableGuardrail(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-950 text-emerald-500 focus:ring-emerald-500"
                />
                <span>NLI Guardrail</span>
              </label>

              <label
                className="flex cursor-pointer items-center gap-2 text-xs text-rose-300"
                title="Appends a fabricated or numerically mutated claim so you can watch VeriCite catch it live"
              >
                <input
                  type="checkbox"
                  checked={injectHallucination}
                  onChange={(e) => setInjectHallucination(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-rose-500/50 bg-slate-950 text-rose-500 focus:ring-rose-500"
                />
                <Flame className="h-3.5 w-3.5 text-rose-400" />
                <span>Inject Hallucination (Demo)</span>
              </label>
            </div>
          </div>
        </form>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Results Grid */}
      {result && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Column: Answer + Claims + Latency */}
          <div className="space-y-5 lg:col-span-7">
            {/* Faithfulness & Guardrail Header */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div
                    className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 text-sm font-semibold ${
                      displayedFaithfulness >= 0.85
                        ? "border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
                        : displayedFaithfulness >= 0.5
                        ? "border-amber-500/30 bg-amber-500/15 text-amber-300"
                        : "border-rose-500/30 bg-rose-500/15 text-rose-300"
                    }`}
                  >
                    {result.abstained ? (
                      <ShieldAlert className="h-4 w-4" />
                    ) : (
                      <Shield className="h-4 w-4" />
                    )}
                    <span>
                      Faithfulness: {(displayedFaithfulness * 100).toFixed(0)}%
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5 text-xs">
                    <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                      {result.supported_count} Supported
                    </span>
                    {result.unsupported_count > 0 && (
                      <span className="rounded-md bg-amber-500/15 px-2 py-0.5 text-amber-300">
                        {result.unsupported_count} Unsupported
                      </span>
                    )}
                    {result.contradicted_count > 0 && (
                      <span className="rounded-md bg-rose-500/15 px-2 py-0.5 text-rose-300">
                        {result.contradicted_count} Contradicted
                      </span>
                    )}
                  </div>
                </div>

                {result.raw_answer !== result.guarded_answer && (
                  <button
                    type="button"
                    onClick={() => setShowRawAnswer((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    <span>{showRawAnswer ? "Viewing Raw Output" : "View Raw Unfiltered"}</span>
                  </button>
                )}
              </div>

              {/* Answer Display */}
              {result.abstained && !showRawAnswer ? (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm leading-relaxed text-amber-100">
                  {result.guarded_answer}
                </div>
              ) : !showRawAnswer && result.claims.length > 0 ? (
                <div className="space-y-3 text-sm leading-7 text-slate-200">
                  <p className="flex flex-wrap gap-x-1.5 gap-y-2">
                    {result.claims.map((claim) => {
                      const st = verdictStyles(claim.verdict);
                      const isRedacted =
                        enableGuardrail && claim.verdict !== "SUPPORTED";
                      return (
                        <span
                          key={claim.claim_id}
                          className={`inline rounded px-1.5 py-0.5 transition ${st.highlight}`}
                          title={`${claim.verdict}: ${claim.explanation}`}
                        >
                          {isRedacted ? (
                            <span className="italic opacity-80">
                              [Redacted {claim.verdict.toLowerCase()} claim: "{claim.text}"]
                            </span>
                          ) : (
                            claim.text
                          )}
                          {claim.cited_indices.map((idx) => (
                            <button
                              key={idx}
                              type="button"
                              onClick={() =>
                                focusEvidenceByCitation(idx, claim.best_evidence_chunk_id)
                              }
                              className="ml-1 inline-flex items-center rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300 hover:bg-cyan-500/20"
                            >
                              [{idx}]
                            </button>
                          ))}
                        </span>
                      );
                    })}
                  </p>
                </div>
              ) : (
                <p className="text-sm leading-relaxed text-slate-200">
                  {showRawAnswer ? result.raw_answer : result.guarded_answer}
                </p>
              )}

              {/* Stage Latency Bar */}
              <div className="mt-5 border-t border-slate-800/80 pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                  <span className="inline-flex items-center gap-1 font-medium text-slate-300">
                    <Clock className="h-3.5 w-3.5 text-cyan-400" />
                    Total Latency: {result.latency.total_ms.toFixed(1)} ms
                  </span>
                  <div className="flex flex-wrap gap-3 font-mono">
                    <span>Retrieve: {result.latency.retrieval_ms}ms</span>
                    <span>Rerank: {result.latency.rerank_ms}ms</span>
                    <span>Gen ({result.llm_backend_used}): {result.latency.generation_ms}ms</span>
                    <span>NLI: {result.latency.verification_ms}ms</span>
                    <span>Guardrail: {result.latency.guardrail_ms}ms</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Claim-by-Claim NLI Inspector */}
            {result.claims.length > 0 && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                <h3 className="mb-3 text-sm font-semibold text-white">
                  Atomic Claim Verification Breakdown ({result.claims.length})
                </h3>
                <div className="space-y-3">
                  {result.claims.map((claim: ClaimVerification) => {
                    const st = verdictStyles(claim.verdict);
                    const Icon = st.icon;
                    return (
                      <div
                        key={claim.claim_id}
                        className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <span
                            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-semibold ${st.badge}`}
                          >
                            <Icon className="h-3.5 w-3.5" />
                            {claim.verdict}
                            {claim.re_retrieved && (
                              <span className="ml-1 rounded bg-slate-900/80 px-1 text-[10px] text-cyan-300">
                                re-checked
                              </span>
                            )}
                          </span>
                          {claim.best_evidence_chunk_id && (
                            <button
                              type="button"
                              onClick={() =>
                                setActiveChunkId(claim.best_evidence_chunk_id)
                              }
                              className="font-mono text-[11px] text-cyan-400 hover:underline"
                            >
                              Focus {claim.best_evidence_chunk_id}
                            </button>
                          )}
                        </div>

                        <p className="mt-2 text-xs leading-relaxed text-slate-200">
                          {claim.text}
                        </p>

                        {/* NLI Probability Triplet Bar */}
                        <div className="mt-3 space-y-1">
                          <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
                            <div
                              style={{ width: `${claim.entailment_score * 100}%` }}
                              className="bg-emerald-500"
                              title={`Entailment ${(claim.entailment_score * 100).toFixed(1)}%`}
                            />
                            <div
                              style={{ width: `${claim.neutral_score * 100}%` }}
                              className="bg-amber-400"
                              title={`Neutral ${(claim.neutral_score * 100).toFixed(1)}%`}
                            />
                            <div
                              style={{ width: `${claim.contradiction_score * 100}%` }}
                              className="bg-rose-500"
                              title={`Contradiction ${(claim.contradiction_score * 100).toFixed(1)}%`}
                            />
                          </div>
                          <div className="flex flex-wrap justify-between gap-2 font-mono text-[10px] text-slate-400">
                            <span className="text-emerald-300">
                              Entail: {(claim.entailment_score * 100).toFixed(1)}%
                            </span>
                            <span className="text-amber-300">
                              Neutral: {(claim.neutral_score * 100).toFixed(1)}%
                            </span>
                            <span className="text-rose-300">
                              Contradict: {(claim.contradiction_score * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>

                        <p className="mt-2 text-[11px] text-slate-400">
                          <span className="font-medium text-slate-300">Verifier Note:</span>{" "}
                          {claim.explanation}
                        </p>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Right Column: Ranked Evidence Passages */}
          <div className="space-y-3 lg:col-span-5">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">
                  Ranked Evidence Passages ({result.evidence.length})
                </h3>
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
                  {result.retrieval_mode}
                </span>
              </div>
              <div className="space-y-3">
                {result.evidence.map((ev) => {
                  const isFocused = activeChunkId === ev.chunk.chunk_id;
                  return (
                    <div
                      key={ev.chunk.chunk_id}
                      onClick={() => setActiveChunkId(ev.chunk.chunk_id)}
                      className={`cursor-pointer rounded-xl border p-3.5 transition ${
                        isFocused
                          ? "border-cyan-400 bg-cyan-500/10 ring-1 ring-cyan-400/40"
                          : "border-slate-800 bg-slate-950/75 hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[11px] font-bold text-cyan-300">
                              [{ev.rank}]
                            </span>
                            <span className="text-xs font-semibold text-white">
                              {ev.chunk.title}
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-400">
                            {ev.chunk.section} &middot;{" "}
                            <span className="font-mono">{ev.chunk.chunk_id}</span>
                          </p>
                        </div>
                      </div>

                      <p className="mt-2 text-xs leading-relaxed text-slate-300">
                        {ev.chunk.text}
                      </p>

                      <div className="mt-2.5 flex flex-wrap gap-2 border-t border-slate-800/70 pt-2 font-mono text-[10px] text-slate-400">
                        <span>BM25: {ev.bm25_score.toFixed(2)}</span>
                        <span>Dense: {ev.dense_score.toFixed(3)}</span>
                        {ev.rrf_score > 0 && (
                          <span>RRF: {ev.rrf_score.toFixed(4)}</span>
                        )}
                        {ev.rerank_score !== 0 && (
                          <span className="text-emerald-300">
                            Rerank: {ev.rerank_score.toFixed(3)}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
