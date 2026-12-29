import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  FileSearch,
  FlaskConical,
  Search,
  Shield,
  ShieldAlert,
  X,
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
import { Alert, type AlertVariant } from "./ui/Alert";
import { Badge, type BadgeVariant } from "./ui/Badge";
import { Button } from "./ui/Button";
import { EmptyState } from "./ui/EmptyState";

interface QueryWorkspaceProps {
  onQueryCompleted?: () => void;
  onNotify?: (text: string, variant?: AlertVariant) => void;
}

const PRESET_QUERIES: { label: string; category: string; query: string }[] = [
  {
    label: "EU AI Act fines",
    category: "Numeric",
    query:
      "What is the maximum administrative fine for violating prohibited AI practices under Article 5 of the EU AI Act?",
  },
  {
    label: "Sepsis shock targets",
    category: "Clinical",
    query:
      "What is the recommended initial Mean Arterial Pressure target, first-line vasopressor, and 3-hour fluid volume for septic shock?",
  },
  {
    label: "HIPAA vs. EU AI Act",
    category: "Cross-doc",
    query:
      "Compare the risk-governance duties across EU AI Act high-risk AI and HIPAA Security Rule risk analyses.",
  },
  {
    label: "FAA drone battery limit",
    category: "Out of scope",
    query:
      "What are the exact FAA Part 107 battery weight limits for commercial drone package delivery in urban airspace?",
  },
];

const RETRIEVER_MODES: { id: RetrievalMode; label: string; hint: string }[] = [
  { id: "bm25", label: "BM25", hint: "Lexical keyword matching via inverted index" },
  { id: "dense", label: "Dense", hint: "Vector cosine similarity search" },
  { id: "hybrid", label: "Hybrid RRF", hint: "BM25 + Dense fused via Reciprocal Rank Fusion (k=60)" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank", hint: "Two-stage RRF followed by cross-scoring reranker" },
];

function verdictMeta(verdict: ClaimVerdict): {
  variant: BadgeVariant;
  highlight: string;
  label: string;
  icon: typeof CheckCircle2;
} {
  switch (verdict) {
    case "SUPPORTED":
      return {
        variant: "supported",
        highlight: "bg-supported-tint/80 border-b border-supported-border text-ink",
        label: "Supported",
        icon: CheckCircle2,
      };
    case "CONTRADICTED":
      return {
        variant: "contradicted",
        highlight: "bg-contradicted-tint border-b border-contradicted-border text-[#7A1811]",
        label: "Contradicted",
        icon: XCircle,
      };
    default:
      return {
        variant: "unsupported",
        highlight: "bg-unsupported-tint border-b border-unsupported-border text-[#6E4000]",
        label: "Unsupported",
        icon: AlertTriangle,
      };
  }
}

export function QueryWorkspace({ onQueryCompleted, onNotify }: QueryWorkspaceProps) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [llmBackend, setLlmBackend] = useState<LLMBackend>("extractive");
  const [enableGuardrail, setEnableGuardrail] = useState(true);
  const [injectHallucination, setInjectHallucination] = useState(false);
  const [showRawAnswer, setShowRawAnswer] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [activeChunkId, setActiveChunkId] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);
  const passageRefs = useRef<Record<string, HTMLDivElement | null>>({});

  // Keyboard shortcut: press "/" outside inputs to focus query bar
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "/") return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }
      e.preventDefault();
      inputRef.current?.focus();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const runVerification = async (
    overrideQuery?: string,
    overrideHallucination?: boolean
  ) => {
    const q = (overrideQuery ?? query).trim();
    if (q.length < 2) return;
    const useHallucination = overrideHallucination ?? injectHallucination;
    setLoading(true);
    setError(null);
    setActiveChunkId(null);
    setCopied(false);
    try {
      const resp = await api.runQuery({
        query: q,
        retrieval_mode: mode,
        top_k: 5,
        enable_guardrail: enableGuardrail,
        llm_backend: llmBackend,
        inject_hallucination: useHallucination,
      });
      setResult(resp);
      setShowRawAnswer(false);
      onQueryCompleted?.();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to complete verification. Please confirm the API is reachable and try again."
      );
    } finally {
      setLoading(false);
    }
  };

  const focusPassage = (chunkId: string | null | undefined) => {
    if (!chunkId) return;
    setActiveChunkId(chunkId);
    const el = passageRefs.current[chunkId];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const focusCitation = (citeIndex: number, fallbackChunkId?: string | null) => {
    if (result && citeIndex >= 1 && citeIndex <= result.evidence.length) {
      focusPassage(result.evidence[citeIndex - 1].chunk.chunk_id);
      return;
    }
    focusPassage(fallbackChunkId);
  };

  const handleCopyAnswer = async () => {
    if (!result) return;
    const text = showRawAnswer ? result.raw_answer : result.guarded_answer;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      onNotify?.("Answer copied to clipboard.", "info");
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      onNotify?.("Clipboard permission denied. Select the text to copy manually.", "warning");
    }
  };

  const displayedFaithfulness = result
    ? showRawAnswer
      ? result.raw_faithfulness
      : result.guarded_faithfulness
    : 0;

  const totalLatencyMs = result ? Math.max(0.01, result.latency.total_ms) : 1;

  const latencySegments = result
    ? [
        { label: "Retrieve", ms: result.latency.retrieval_ms, color: "#174E63" },
        { label: "Rerank", ms: result.latency.rerank_ms, color: "#3A7A91" },
        { label: "Generate", ms: result.latency.generation_ms, color: "#64748B" },
        { label: "NLI Verify", ms: result.latency.verification_ms, color: "#146C43" },
        { label: "Guardrail", ms: result.latency.guardrail_ms, color: "#B7791F" },
      ]
    : [];

  return (
    <div className="vc-enter space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-hairline pb-5">
        <div>
          <h1 className="font-serif text-[26px] font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
            Verify &amp; Inspect Claims
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-ink-secondary">
            Query your indexed corpus using hybrid retrieval, inspect every atomic claim against
            its cited source passage, and test abstention or contradiction guardrails.
          </p>
        </div>
        <span className="hidden items-center gap-1.5 text-xs text-ink-muted sm:inline-flex">
          Press
          <kbd className="rounded border border-hairline-strong bg-surface px-1.5 py-0.5 font-mono text-[11px] text-ink-secondary">
            /
          </kbd>
          to focus search
        </span>
      </div>

      {/* Unified Query Composer */}
      <section
        aria-label="Query composer"
        className="rounded-lg border border-hairline bg-surface p-4 shadow-card sm:p-5"
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runVerification();
          }}
          className="space-y-4"
        >
          <div>
            <label htmlFor="vericite-query-input" className="sr-only">
              Ask a question against the indexed corpus
            </label>
            <div className="flex flex-col gap-2.5 sm:flex-row">
              <div className="relative flex-1">
                <Search
                  className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted"
                  aria-hidden="true"
                />
                <input
                  id="vericite-query-input"
                  ref={inputRef}
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Ask a verifiable question (e.g., HIPAA breach deadline, sepsis fluid dose, EU AI Act fines)..."
                  className="h-10 w-full rounded-md border border-hairline-strong bg-canvas pl-9 pr-9 text-sm text-ink placeholder:text-ink-muted transition-colors focus:border-accent focus:bg-surface focus:outline-none focus:ring-2 focus:ring-accent/15"
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => {
                      setQuery("");
                      inputRef.current?.focus();
                    }}
                    aria-label="Clear query"
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-ink-muted hover:text-ink"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
              <Button
                type="submit"
                variant="primary"
                loading={loading}
                disabled={query.trim().length < 2}
                leftIcon={<Shield className="h-4 w-4" aria-hidden="true" />}
                className="h-10 px-5"
              >
                {loading ? "Verifying..." : "Retrieve & Verify"}
              </Button>
            </div>
          </div>

          {/* Preset prompts */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-xs text-ink-muted">Examples:</span>
            {PRESET_QUERIES.map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => {
                  setQuery(preset.query);
                  runVerification(preset.query);
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-hairline bg-canvas px-2.5 py-1 text-xs text-ink-secondary transition-colors hover:border-hairline-strong hover:bg-subtle hover:text-ink"
              >
                <span className="font-mono text-[10px] uppercase tracking-wide text-ink-muted">
                  {preset.category}
                </span>
                <span className="font-medium text-ink">{preset.label}</span>
              </button>
            ))}
          </div>

          {/* Configuration Controls */}
          <div className="flex flex-col gap-3 border-t border-hairline pt-3.5 xl:flex-row xl:items-center xl:justify-between">
            {/* Segmented Retrieval Mode */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-ink-secondary">Retriever</span>
              <div
                role="radiogroup"
                aria-label="Retrieval mode"
                className="inline-flex flex-wrap rounded-md border border-hairline bg-subtle p-0.5"
              >
                {RETRIEVER_MODES.map((m) => {
                  const selected = mode === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      title={m.hint}
                      onClick={() => setMode(m.id)}
                      className={`rounded-[5px] px-2.5 py-1 text-xs font-medium transition-colors ${
                        selected
                          ? "bg-surface text-ink shadow-card"
                          : "text-ink-secondary hover:text-ink"
                      }`}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Secondary Controls */}
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2.5">
              <label className="inline-flex items-center gap-2 text-xs text-ink-secondary">
                <span className="font-medium">Generator</span>
                <select
                  value={llmBackend}
                  onChange={(e) => setLlmBackend(e.target.value as LLMBackend)}
                  className="h-8 rounded-md border border-hairline-strong bg-surface px-2.5 text-xs text-ink focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/15"
                >
                  <option value="extractive">Extractive (built-in)</option>
                  <option value="ollama">Ollama (local)</option>
                  <option value="openai">OpenAI</option>
                  <option value="gemini">Gemini</option>
                </select>
              </label>

              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-ink">
                <input
                  type="checkbox"
                  checked={enableGuardrail}
                  onChange={(e) => setEnableGuardrail(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-hairline-strong text-accent focus:ring-accent"
                />
                <span>NLI guardrail</span>
              </label>

              <label
                className="inline-flex cursor-pointer items-center gap-2 text-xs text-ink-secondary"
                title="Appends a fabricated or numerically mutated claim so you can inspect the contradiction detector live"
              >
                <input
                  type="checkbox"
                  checked={injectHallucination}
                  onChange={(e) => setInjectHallucination(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-hairline-strong text-contradicted focus:ring-contradicted"
                />
                <FlaskConical className="h-3.5 w-3.5 text-contradicted" aria-hidden="true" />
                <span>Simulate hallucination</span>
              </label>
            </div>
          </div>
        </form>
      </section>

      {error && (
        <Alert variant="error" title="Verification failed" onDismiss={() => setError(null)}>
          {error}
        </Alert>
      )}

      {/* Initial Empty State */}
      {!result && !loading && (
        <div className="space-y-4">
          <EmptyState
            icon={<FileSearch className="h-5 w-5" aria-hidden="true" />}
            title="Submit a question to audit claim faithfulness"
            description="VeriCite retrieves relevant sections, synthesizes a cited answer, decomposes it into atomic factual claims, and scores each claim for entailment, neutrality, or contradiction."
            actions={
              <>
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => {
                    const q = PRESET_QUERIES[1].query;
                    setQuery(q);
                    setInjectHallucination(false);
                    runVerification(q, false);
                  }}
                >
                  Try clinical example
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  leftIcon={<FlaskConical className="h-3.5 w-3.5 text-contradicted" aria-hidden="true" />}
                  onClick={() => {
                    const q = PRESET_QUERIES[0].query;
                    setQuery(q);
                    setInjectHallucination(true);
                    runVerification(q, true);
                  }}
                >
                  Test hallucination guardrail
                </Button>
              </>
            }
          />
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            {[
              {
                step: "01",
                title: "Two-stage retrieval",
                detail: "BM25 lexical search and dense vector cosine similarity fused with RRF (k=60), then reranked.",
              },
              {
                step: "02",
                title: "Atomic claim audit",
                detail: "Every sentence is decomposed and checked against source text for numeric accuracy and polarity.",
              },
              {
                step: "03",
                title: "Guardrail abstention",
                detail: "Unverified claims trigger secondary retrieval and are redacted or withheld when unsupported.",
              },
            ].map((item) => (
              <div
                key={item.step}
                className="rounded-lg border border-hairline bg-surface px-4 py-3.5"
              >
                <span className="font-mono text-[11px] font-medium text-accent">
                  {item.step}
                </span>
                <h3 className="mt-1 text-sm font-semibold text-ink">{item.title}</h3>
                <p className="mt-1 text-xs leading-relaxed text-ink-secondary">{item.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Results Split View */}
      {result && (
        <div className="vc-enter grid grid-cols-1 items-start gap-6 xl:grid-cols-12">
          {/* Left Column: Answer, Claims, Latency */}
          <div className="space-y-6 xl:col-span-7">
            {/* Synthesized Answer Sheet */}
            <article className="rounded-lg border border-hairline bg-surface p-5 shadow-card sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-4">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge
                    variant={
                      displayedFaithfulness >= 0.85
                        ? "supported"
                        : displayedFaithfulness >= 0.5
                        ? "unsupported"
                        : "contradicted"
                    }
                    className="tabular-nums px-2 py-1 text-xs"
                  >
                    {result.abstained ? (
                      <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <Shield className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    Faithfulness {(displayedFaithfulness * 100).toFixed(0)}%
                  </Badge>

                  <span className="text-xs text-ink-muted">&middot;</span>

                  <span className="tabular-nums text-xs text-ink-secondary">
                    <strong className="font-medium text-supported">
                      {result.supported_count}
                    </strong>{" "}
                    supported
                    {result.unsupported_count > 0 && (
                      <>
                        {", "}
                        <strong className="font-medium text-unsupported">
                          {result.unsupported_count}
                        </strong>{" "}
                        unsupported
                      </>
                    )}
                    {result.contradicted_count > 0 && (
                      <>
                        {", "}
                        <strong className="font-medium text-contradicted">
                          {result.contradicted_count}
                        </strong>{" "}
                        contradicted
                      </>
                    )}
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  {result.raw_answer !== result.guarded_answer && (
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => setShowRawAnswer((v) => !v)}
                    >
                      {showRawAnswer ? "Show guarded" : "Compare raw output"}
                    </Button>
                  )}
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={handleCopyAnswer}
                    leftIcon={
                      copied ? (
                        <Check className="h-3.5 w-3.5 text-supported" aria-hidden="true" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      )
                    }
                  >
                    {copied ? "Copied" : "Copy"}
                  </Button>
                </div>
              </div>

              {/* Answer Body */}
              <div className="py-5">
                {result.abstained && !showRawAnswer ? (
                  <Alert variant="warning" title="Insufficient evidence — response withheld">
                    {result.guarded_answer}
                  </Alert>
                ) : !showRawAnswer && result.claims.length > 0 ? (
                  <p className="text-[15px] leading-[1.78] text-ink">
                    {result.claims.map((claim, idx) => {
                      const meta = verdictMeta(claim.verdict);
                      const redacted = enableGuardrail && claim.verdict !== "SUPPORTED";
                      return (
                        <span key={claim.claim_id}>
                          <span
                            className={`rounded-[3px] px-1 py-0.5 transition-colors ${meta.highlight}`}
                            title={`${meta.label}: ${claim.explanation}`}
                          >
                            {redacted ? (
                              <span className="italic">
                                [Redacted {meta.label.toLowerCase()} claim: &ldquo;{claim.text}
                                &rdquo;]
                              </span>
                            ) : (
                              claim.text
                            )}
                          </span>
                          {claim.cited_indices.map((cIdx) => (
                            <button
                              key={cIdx}
                              type="button"
                              onClick={() => focusCitation(cIdx, claim.best_evidence_chunk_id)}
                              aria-label={`Jump to source passage ${cIdx}`}
                              className="ml-0.5 inline-flex align-super items-center rounded border border-accent-border bg-accent-tint px-1 font-mono text-[10px] font-medium leading-[1.2] text-accent transition-colors hover:bg-accent hover:text-white"
                            >
                              {cIdx}
                            </button>
                          ))}
                          {idx < result.claims.length - 1 ? " " : ""}
                        </span>
                      );
                    })}
                  </p>
                ) : (
                  <p className="text-[15px] leading-[1.78] text-ink">
                    {showRawAnswer ? result.raw_answer : result.guarded_answer}
                  </p>
                )}
              </div>

              {/* Proportional Stage Latency Bar */}
              <div className="border-t border-hairline pt-4">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-ink-secondary">
                    Pipeline latency
                    <span className="ml-2 font-mono text-[11px] font-normal text-ink-muted">
                      {result.llm_backend_used}
                    </span>
                  </span>
                  <span className="tabular-nums font-mono font-medium text-ink">
                    {result.latency.total_ms.toFixed(1)} ms total
                  </span>
                </div>
                <div
                  className="flex h-2 w-full overflow-hidden rounded-full bg-subtle"
                  role="img"
                  aria-label="Proportional breakdown of pipeline stage latency"
                >
                  {latencySegments.map((seg) => {
                    const pct = Math.max(seg.ms > 0 ? 3 : 0, (seg.ms / totalLatencyMs) * 100);
                    return (
                      <div
                        key={seg.label}
                        style={{ width: `${pct}%`, backgroundColor: seg.color }}
                        title={`${seg.label}: ${seg.ms.toFixed(2)} ms`}
                      />
                    );
                  })}
                </div>
                <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-ink-secondary">
                  {latencySegments.map((seg) => (
                    <span key={seg.label} className="inline-flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: seg.color }}
                        aria-hidden="true"
                      />
                      <span>{seg.label}</span>
                      <span className="tabular-nums font-mono text-ink-muted">
                        {seg.ms.toFixed(1)}ms
                      </span>
                    </span>
                  ))}
                </div>
              </div>
            </article>

            {/* Atomic Claim Audit Breakdown */}
            {result.claims.length > 0 && (
              <section
                aria-labelledby="claim-audit-heading"
                className="rounded-lg border border-hairline bg-surface shadow-card"
              >
                <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
                  <h2 id="claim-audit-heading" className="text-sm font-semibold text-ink">
                    Atomic Claim Audit
                  </h2>
                  <span className="tabular-nums font-mono text-xs text-ink-muted">
                    {result.claims.length} claims
                  </span>
                </div>

                <ul className="divide-y divide-hairline">
                  {result.claims.map((claim: ClaimVerification) => {
                    const meta = verdictMeta(claim.verdict);
                    const Icon = meta.icon;
                    return (
                      <li key={claim.claim_id} className="px-5 py-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant={meta.variant}>
                              <Icon className="h-3 w-3" aria-hidden="true" />
                              {meta.label}
                            </Badge>
                            {claim.re_retrieved && (
                              <Badge variant="accent">Re-retrieved</Badge>
                            )}
                          </div>
                          {claim.best_evidence_chunk_id && (
                            <button
                              type="button"
                              onClick={() => focusPassage(claim.best_evidence_chunk_id)}
                              className="font-mono text-[11px] text-accent hover:underline"
                            >
                              Inspect {claim.best_evidence_chunk_id}
                            </button>
                          )}
                        </div>

                        <p className="mt-2 text-sm leading-relaxed text-ink">{claim.text}</p>

                        {/* NLI Probability Distribution */}
                        <div className="mt-3">
                          <div
                            className="flex h-1.5 w-full overflow-hidden rounded-full bg-subtle"
                            role="img"
                            aria-label={`Entailment ${(claim.entailment_score * 100).toFixed(0)}%, Neutral ${(claim.neutral_score * 100).toFixed(0)}%, Contradiction ${(claim.contradiction_score * 100).toFixed(0)}%`}
                          >
                            <div
                              style={{ width: `${claim.entailment_score * 100}%` }}
                              className="bg-supported"
                            />
                            <div
                              style={{ width: `${claim.neutral_score * 100}%` }}
                              className="bg-[#C28219]"
                            />
                            <div
                              style={{ width: `${claim.contradiction_score * 100}%` }}
                              className="bg-contradicted"
                            />
                          </div>
                          <div className="tabular-nums mt-1.5 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-ink-secondary">
                            <span>
                              Entail{" "}
                              <strong className="font-medium text-supported">
                                {(claim.entailment_score * 100).toFixed(1)}%
                              </strong>
                            </span>
                            <span>
                              Neutral{" "}
                              <strong className="font-medium text-unsupported">
                                {(claim.neutral_score * 100).toFixed(1)}%
                              </strong>
                            </span>
                            <span>
                              Contradict{" "}
                              <strong className="font-medium text-contradicted">
                                {(claim.contradiction_score * 100).toFixed(1)}%
                              </strong>
                            </span>
                          </div>
                        </div>

                        <p className="mt-2 text-xs text-ink-muted">
                          <span className="font-medium text-ink-secondary">Note:</span>{" "}
                          {claim.explanation}
                        </p>
                      </li>
                    );
                  })}
                </ul>
              </section>
            )}
          </div>

          {/* Right Column: Sticky Source Passages Rail */}
          <aside
            aria-labelledby="sources-heading"
            className="rounded-lg border border-hairline bg-surface shadow-card xl:sticky xl:top-6 xl:col-span-5"
          >
            <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
              <h2 id="sources-heading" className="text-sm font-semibold text-ink">
                Source Passages
              </h2>
              <Badge variant="neutral" className="font-mono">
                {result.retrieval_mode}
              </Badge>
            </div>

            <div className="divide-y divide-hairline xl:max-h-[calc(100vh-8rem)] xl:overflow-y-auto">
              {result.evidence.map((ev) => {
                const isFocused = activeChunkId === ev.chunk.chunk_id;
                return (
                  <div
                    key={ev.chunk.chunk_id}
                    ref={(el) => {
                      passageRefs.current[ev.chunk.chunk_id] = el;
                    }}
                    onClick={() => setActiveChunkId(ev.chunk.chunk_id)}
                    className={`cursor-pointer border-l-[3px] px-5 py-4 transition-colors ${
                      isFocused
                        ? "border-l-accent bg-accent-tint/60"
                        : "border-l-transparent hover:bg-canvas"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="tabular-nums inline-flex h-5 min-w-[20px] items-center justify-center rounded border border-accent-border bg-accent-tint px-1 font-mono text-[10px] font-semibold text-accent">
                            {ev.rank}
                          </span>
                          <h3 className="truncate text-[13px] font-semibold text-ink">
                            {ev.chunk.title}
                          </h3>
                        </div>
                        <p className="mt-1 truncate text-[11px] text-ink-muted">
                          {ev.chunk.section} &middot;{" "}
                          <span className="font-mono">{ev.chunk.chunk_id}</span>
                        </p>
                      </div>
                    </div>

                    <p className="mt-2.5 text-[13px] leading-relaxed text-ink-secondary">
                      {ev.chunk.text}
                    </p>

                    <div className="tabular-nums mt-3 flex flex-wrap gap-x-3 gap-y-1 font-mono text-[10px] text-ink-muted">
                      <span>BM25 {ev.bm25_score.toFixed(2)}</span>
                      <span>Dense {ev.dense_score.toFixed(3)}</span>
                      {ev.rrf_score > 0 && <span>RRF {ev.rrf_score.toFixed(4)}</span>}
                      {ev.rerank_score !== 0 && (
                        <span className="font-medium text-accent">
                          Rerank {ev.rerank_score.toFixed(3)}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
