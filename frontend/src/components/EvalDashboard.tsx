import { useEffect, useMemo, useState } from "react";
import { BarChart3, CheckCircle2, Loader2, Play, ShieldCheck, XCircle } from "lucide-react";
import { api } from "../api";
import type { EvalSummary, ModeEvalMetrics } from "../types";
import { Alert, type AlertVariant } from "./ui/Alert";
import { Badge } from "./ui/Badge";
import { Button } from "./ui/Button";
import { EmptyState } from "./ui/EmptyState";

interface EvalDashboardProps {
  onNotify?: (text: string, variant?: AlertVariant) => void;
}

function GroupedBarChart({
  title,
  subtitle,
  modes,
  metrics,
}: {
  title: string;
  subtitle: string;
  modes: ModeEvalMetrics[];
  metrics: { key: keyof ModeEvalMetrics; label: string; color: string }[];
}) {
  const width = 560;
  const height = 228;
  const padLeft = 44;
  const padRight = 14;
  const padBottom = 38;
  const padTop = 22;
  const chartW = width - padLeft - padRight;
  const chartH = height - padTop - padBottom;
  const groupW = chartW / Math.max(1, modes.length);
  const barW = Math.min(26, (groupW - 22) / metrics.length);

  return (
    <figure className="rounded-lg border border-hairline bg-surface p-5 shadow-card">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-ink">{title}</h3>
          <p className="mt-0.5 text-xs text-ink-muted">{subtitle}</p>
        </div>
        <div className="flex flex-wrap gap-3 text-[11px] text-ink-secondary">
          {metrics.map((m) => (
            <span key={String(m.key)} className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-2.5 rounded-[2px]"
                style={{ backgroundColor: m.color }}
                aria-hidden="true"
              />
              {m.label}
            </span>
          ))}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label={title}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = padTop + chartH * (1 - tick);
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke={tick === 0 ? "#D1CDC3" : "#ECEAE4"}
              />
              <text
                x={padLeft - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-[#6B7280] font-mono text-[10px]"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          );
        })}

        {modes.map((modeRow, gIdx) => {
          const totalGroupBarsW = metrics.length * barW + (metrics.length - 1) * 5;
          const groupStart = padLeft + gIdx * groupW + (groupW - totalGroupBarsW) / 2;
          return (
            <g key={modeRow.mode}>
              {metrics.map((m, mIdx) => {
                const val = Math.max(0, Math.min(1, Number(modeRow[m.key])));
                const barH = val * chartH;
                const x = groupStart + mIdx * (barW + 5);
                const y = padTop + chartH - barH;
                return (
                  <g key={String(m.key)}>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={barH}
                      rx={3}
                      fill={m.color}
                    >
                      <title>
                        {modeRow.mode} — {m.label}: {(val * 100).toFixed(1)}%
                      </title>
                    </rect>
                    <text
                      x={x + barW / 2}
                      y={y - 5}
                      textAnchor="middle"
                      className="fill-[#4B5563] font-mono text-[9px]"
                    >
                      {(val * 100).toFixed(0)}
                    </text>
                  </g>
                );
              })}
              <text
                x={padLeft + gIdx * groupW + groupW / 2}
                y={height - 12}
                textAnchor="middle"
                className="fill-[#14171A] font-mono text-[11px] font-medium"
              >
                {modeRow.mode}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

const CATEGORY_LABELS: Record<string, string> = {
  all: "All",
  numeric: "Numeric",
  factual: "Factual",
  multi_section: "Multi-section",
  adversarial_contradiction: "Adversarial",
  unanswerable: "Unanswerable",
};

export function EvalDashboard({ onNotify }: EvalDashboardProps) {
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [categoryFilter, setCategoryFilter] = useState("all");

  useEffect(() => {
    (async () => {
      try {
        const res = await api.getEvalResults();
        setSummary(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load evaluation results.");
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  const handleRunEval = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.runLiveEval();
      setSummary(res);
      onNotify?.(
        `Completed ${res.benchmark_size}-query evaluation across ${res.modes.length} retrieval modes.`,
        "success"
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Benchmark execution failed.";
      setError(msg);
      onNotify?.(msg, "error");
    } finally {
      setRunning(false);
    }
  };

  const bestMode = summary?.modes.find((m) => m.mode === "hybrid_rerank") ?? null;

  const filteredQueries = useMemo(() => {
    const rows = summary?.per_query_best_mode ?? [];
    if (categoryFilter === "all") return rows;
    return rows.filter((q) => q.category === categoryFilter);
  }, [summary, categoryFilter]);

  return (
    <div className="vc-enter space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-hairline pb-5">
        <div>
          <h1 className="font-serif text-[26px] font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
            Evaluation Suite
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-ink-secondary">
            Automated 4-mode ablation comparing BM25, Dense vector search, Hybrid RRF, and
            two-stage Hybrid + Rerank with NLI guardrails across{" "}
            {summary?.benchmark_size ?? 30} curated queries.
          </p>
        </div>
        <Button
          variant="primary"
          loading={running}
          onClick={handleRunEval}
          leftIcon={<Play className="h-3.5 w-3.5" aria-hidden="true" />}
        >
          {running ? "Running benchmark..." : "Run live benchmark"}
        </Button>
      </div>

      {error && (
        <Alert variant="error" onDismiss={() => setError(null)}>
          {error}
        </Alert>
      )}

      {loading ? (
        <div className="flex items-center justify-center rounded-lg border border-hairline bg-surface py-16 text-sm text-ink-secondary">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />
          Loading benchmark results...
        </div>
      ) : !summary ? (
        <EmptyState
          icon={<BarChart3 className="h-5 w-5" aria-hidden="true" />}
          title="No benchmark results saved yet"
          description="Execute the 30-query suite to generate Recall@5, MRR, NDCG@5, faithfulness, abstention accuracy, and hallucination catch rates across all four modes."
          actions={
            <Button variant="primary" size="sm" onClick={handleRunEval} loading={running}>
              Run live benchmark
            </Button>
          }
        />
      ) : (
        <>
          {/* KPI Highlight Strip for Recommended Pipeline */}
          {bestMode && (
            <section aria-label="Recommended pipeline summary">
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                {[
                  {
                    label: "Recall@5",
                    value: `${(bestMode.recall_at_5 * 100).toFixed(1)}%`,
                    sub: "hybrid_rerank",
                  },
                  {
                    label: "MRR",
                    value: bestMode.mrr.toFixed(3),
                    sub: "Mean reciprocal rank",
                  },
                  {
                    label: "Faithfulness",
                    value: `${(bestMode.faithfulness * 100).toFixed(1)}%`,
                    sub: "With NLI guardrail",
                  },
                  {
                    label: "Hallucination Catch",
                    value: `${(bestMode.hallucination_catch_rate * 100).toFixed(1)}%`,
                    sub: "Adversarial & mutated",
                  },
                ].map((kpi) => (
                  <div
                    key={kpi.label}
                    className="rounded-lg border border-hairline bg-surface px-4 py-3.5 shadow-card"
                  >
                    <div className="text-[11px] font-medium uppercase tracking-wide text-ink-muted">
                      {kpi.label}
                    </div>
                    <div className="tabular-nums mt-1 font-mono text-2xl font-medium text-ink">
                      {kpi.value}
                    </div>
                    <div className="mt-0.5 text-[11px] text-ink-muted">{kpi.sub}</div>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Charts */}
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
            <GroupedBarChart
              title="Retrieval quality (IR metrics)"
              subtitle="Document-level ranking performance on answerable benchmark queries"
              modes={summary.modes}
              metrics={[
                { key: "recall_at_5", label: "Recall@5", color: "#174E63" },
                { key: "mrr", label: "MRR", color: "#4A7C9B" },
                { key: "ndcg_at_5", label: "NDCG@5", color: "#64748B" },
              ]}
            />
            <GroupedBarChart
              title="Faithfulness & guardrail safety"
              subtitle="Supported claim ratio, out-of-scope abstention, and contradiction detection"
              modes={summary.modes}
              metrics={[
                { key: "faithfulness", label: "Faithfulness", color: "#146C43" },
                { key: "abstention_accuracy", label: "Abstention", color: "#B7791F" },
                { key: "hallucination_catch_rate", label: "Catch rate", color: "#B42318" },
              ]}
            />
          </div>

          {/* Ablation Comparison Table */}
          <section
            aria-labelledby="ablation-table-title"
            className="rounded-lg border border-hairline bg-surface shadow-card"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
              <h2 id="ablation-table-title" className="text-sm font-semibold text-ink">
                4-Mode Ablation Comparison
              </h2>
              <span className="font-mono text-[11px] text-ink-muted">
                Last run: {new Date(summary.generated_at).toLocaleString()}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] text-left text-xs">
                <thead>
                  <tr className="border-b border-hairline bg-subtle text-[11px] font-semibold uppercase tracking-[0.04em] text-ink-secondary">
                    <th className="py-2.5 pl-5 pr-4">Pipeline Mode</th>
                    <th className="py-2.5 px-3 text-right">Recall@3</th>
                    <th className="py-2.5 px-3 text-right">Recall@5</th>
                    <th className="py-2.5 px-3 text-right">MRR</th>
                    <th className="py-2.5 px-3 text-right">NDCG@5</th>
                    <th className="py-2.5 px-3 text-right">Faithfulness</th>
                    <th className="py-2.5 px-3 text-right">Abstain Acc</th>
                    <th className="py-2.5 px-3 text-right">Catch Rate</th>
                    <th className="py-2.5 pl-3 pr-5 text-right">Mean / p95 (ms)</th>
                  </tr>
                </thead>
                <tbody className="tabular-nums divide-y divide-hairline font-mono">
                  {summary.modes.map((m) => {
                    const isRecommended = m.mode === "hybrid_rerank";
                    return (
                      <tr
                        key={m.mode}
                        className={
                          isRecommended ? "bg-accent-tint/45 text-ink" : "text-ink-secondary"
                        }
                      >
                        <td className="py-3 pl-5 pr-4 font-sans">
                          <span className="inline-flex items-center gap-2 font-medium text-ink">
                            {isRecommended && (
                              <ShieldCheck className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                            )}
                            {m.mode}
                            {m.guardrail_enabled && <Badge variant="accent">Guardrail</Badge>}
                          </span>
                        </td>
                        <td className="py-3 px-3 text-right">{(m.recall_at_3 * 100).toFixed(1)}%</td>
                        <td className="py-3 px-3 text-right">{(m.recall_at_5 * 100).toFixed(1)}%</td>
                        <td className="py-3 px-3 text-right">{m.mrr.toFixed(3)}</td>
                        <td className="py-3 px-3 text-right">{m.ndcg_at_5.toFixed(3)}</td>
                        <td className="py-3 px-3 text-right font-medium text-supported">
                          {(m.faithfulness * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-3 text-right">
                          {(m.abstention_accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-3 text-right">
                          {(m.hallucination_catch_rate * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 pl-3 pr-5 text-right">
                          {m.mean_latency_ms.toFixed(1)} / {m.p95_latency_ms.toFixed(1)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Per-Query Diagnostic Explorer */}
          {summary.per_query_best_mode.length > 0 && (
            <section
              aria-labelledby="per-query-heading"
              className="rounded-lg border border-hairline bg-surface shadow-card"
            >
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3.5">
                <div>
                  <h2 id="per-query-heading" className="text-sm font-semibold text-ink">
                    Per-Query Diagnostics ({filteredQueries.length})
                  </h2>
                  <p className="text-xs text-ink-muted">
                    Individual outcomes from <code className="font-mono">hybrid_rerank</code> + guardrail
                  </p>
                </div>

                <div className="flex flex-wrap gap-1">
                  {Object.entries(CATEGORY_LABELS).map(([key, label]) => {
                    const active = categoryFilter === key;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setCategoryFilter(key)}
                        className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                          active
                            ? "bg-accent text-white"
                            : "border border-hairline bg-canvas text-ink-secondary hover:bg-subtle hover:text-ink"
                        }`}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[680px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-hairline bg-subtle text-[11px] font-semibold uppercase tracking-[0.04em] text-ink-secondary">
                      <th className="py-2.5 pl-5 pr-2">ID</th>
                      <th className="py-2.5 px-3">Question</th>
                      <th className="py-2.5 px-3">Category</th>
                      <th className="py-2.5 px-3 text-right">R@5</th>
                      <th className="py-2.5 px-3 text-right">MRR</th>
                      <th className="py-2.5 pl-3 pr-5 text-right">Outcome</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline">
                    {filteredQueries.map((row) => {
                      const expectedAbstain = !row.answerable;
                      const abstainOk = expectedAbstain ? row.abstained : !row.abstained;
                      return (
                        <tr key={row.id} className="hover:bg-canvas">
                          <td className="py-2.5 pl-5 pr-2 font-mono text-ink-muted">
                            {row.id}
                          </td>
                          <td className="max-w-md py-2.5 px-3 text-ink">
                            {row.question}
                          </td>
                          <td className="py-2.5 px-3">
                            <Badge variant="neutral">
                              {CATEGORY_LABELS[row.category] ?? row.category}
                            </Badge>
                          </td>
                          <td className="tabular-nums py-2.5 px-3 text-right font-mono text-ink-secondary">
                            {(row.recall_at_5 * 100).toFixed(0)}%
                          </td>
                          <td className="tabular-nums py-2.5 px-3 text-right font-mono text-ink-secondary">
                            {row.reciprocal_rank.toFixed(2)}
                          </td>
                          <td className="py-2.5 pl-3 pr-5 text-right">
                            {row.contradiction_caught !== null ? (
                              <Badge
                                variant={row.contradiction_caught ? "supported" : "contradicted"}
                              >
                                {row.contradiction_caught ? (
                                  <>
                                    <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                                    Caught
                                  </>
                                ) : (
                                  <>
                                    <XCircle className="h-3 w-3" aria-hidden="true" />
                                    Missed
                                  </>
                                )}
                              </Badge>
                            ) : !row.answerable ? (
                              <Badge variant={abstainOk ? "supported" : "unsupported"}>
                                {row.abstained ? "Abstained" : "Answered"}
                              </Badge>
                            ) : (
                              <Badge variant={row.faithfulness >= 0.9 ? "supported" : "unsupported"}>
                                Faith {(row.faithfulness * 100).toFixed(0)}%
                              </Badge>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
