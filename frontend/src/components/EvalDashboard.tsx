import { useEffect, useState } from "react";
import { Loader2, Play, Trophy } from "lucide-react";
import { api } from "../api";
import type { EvalSummary, ModeEvalMetrics } from "../types";

function GroupedBarChart({
  title,
  modes,
  metrics,
}: {
  title: string;
  modes: ModeEvalMetrics[];
  metrics: { key: keyof ModeEvalMetrics; label: string; color: string }[];
}) {
  const width = 560;
  const height = 220;
  const padLeft = 40;
  const padBottom = 34;
  const padTop = 20;
  const chartW = width - padLeft - 20;
  const chartH = height - padTop - padBottom;
  const groupW = chartW / Math.max(1, modes.length);
  const barW = Math.min(26, (groupW - 20) / metrics.length);

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          {title}
        </h4>
        <div className="flex flex-wrap gap-3 text-[11px] text-slate-400">
          {metrics.map((m) => (
            <span key={String(m.key)} className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-2.5 rounded-sm"
                style={{ backgroundColor: m.color }}
              />
              {m.label}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = padTop + chartH * (1 - tick);
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - 12}
                y2={y}
                stroke="#1e293b"
                strokeDasharray="3 3"
              />
              <text
                x={padLeft - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-500 font-mono text-[10px]"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          );
        })}

        {modes.map((modeRow, gIdx) => {
          const groupStart = padLeft + gIdx * groupW + (groupW - metrics.length * barW - (metrics.length - 1) * 4) / 2;
          return (
            <g key={modeRow.mode}>
              {metrics.map((m, mIdx) => {
                const rawVal = Number(modeRow[m.key]);
                const val = Math.max(0, Math.min(1, rawVal));
                const barH = val * chartH;
                const x = groupStart + mIdx * (barW + 4);
                const y = padTop + chartH - barH;
                return (
                  <g key={String(m.key)}>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={barH}
                      rx={4}
                      fill={m.color}
                      opacity={0.9}
                    />
                    <text
                      x={x + barW / 2}
                      y={y - 4}
                      textAnchor="middle"
                      className="fill-slate-300 font-mono text-[9px]"
                    >
                      {(val * 100).toFixed(0)}
                    </text>
                  </g>
                );
              })}
              <text
                x={padLeft + gIdx * groupW + groupW / 2}
                y={height - 10}
                textAnchor="middle"
                className="fill-slate-300 font-mono text-[11px]"
              >
                {modeRow.mode}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function EvalDashboard() {
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const res = await api.getEvalResults();
        setSummary(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load evaluation results");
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
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark execution failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-base font-semibold text-white">
            Automated 4-Mode RAG & Guardrail Ablation Suite
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Compares BM25, Dense Vector, Hybrid RRF, and Hybrid + Rerank + NLI Guardrail
            across {summary?.benchmark_size ?? 30} curated queries (numeric, multi-section,
            adversarial contradictions, and unanswerable).
          </p>
        </div>

        <button
          type="button"
          onClick={handleRunEval}
          disabled={running}
          className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-emerald-500 px-4 py-2.5 text-xs font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
        >
          {running ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Running 30-Query Benchmark...</span>
            </>
          ) : (
            <>
              <Play className="h-4 w-4" />
              <span>Run Live Benchmark</span>
            </>
          )}
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center py-12 text-slate-400">
          <Loader2 className="mr-2 h-5 w-5 animate-spin" />
          Loading benchmark results...
        </div>
      ) : !summary ? (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/40 p-8 text-center text-sm text-slate-400">
          No saved evaluation results yet. Click{" "}
          <span className="font-semibold text-cyan-300">Run Live Benchmark</span> above to
          generate `eval_results.json`.
        </div>
      ) : (
        <>
          {/* Charts */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <GroupedBarChart
              title="Retrieval Quality (IR Metrics)"
              modes={summary.modes}
              metrics={[
                { key: "recall_at_5", label: "Recall@5", color: "#10b981" },
                { key: "mrr", label: "MRR", color: "#06b6d4" },
                { key: "ndcg_at_5", label: "NDCG@5", color: "#8b5cf6" },
              ]}
            />
            <GroupedBarChart
              title="Faithfulness & Guardrail Safety"
              modes={summary.modes}
              metrics={[
                { key: "faithfulness", label: "Faithfulness", color: "#10b981" },
                { key: "abstention_accuracy", label: "Abstention Acc", color: "#f59e0b" },
                { key: "hallucination_catch_rate", label: "Catch Rate", color: "#f43f5e" },
              ]}
            />
          </div>

          {/* Ablation Table */}
          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">
                Ablation Comparison Table
              </h3>
              <span className="font-mono text-[11px] text-slate-400">
                Generated: {new Date(summary.generated_at).toLocaleString()}
              </span>
            </div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                  <th className="py-2.5 pr-4">Pipeline Mode</th>
                  <th className="py-2.5 px-3">Recall@3</th>
                  <th className="py-2.5 px-3">Recall@5</th>
                  <th className="py-2.5 px-3">MRR</th>
                  <th className="py-2.5 px-3">NDCG@5</th>
                  <th className="py-2.5 px-3">Faithfulness</th>
                  <th className="py-2.5 px-3">Abstain Acc</th>
                  <th className="py-2.5 px-3">Catch Rate</th>
                  <th className="py-2.5 pl-3 text-right">Mean / p95 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {summary.modes.map((m) => {
                  const isBest = m.mode === "hybrid_rerank";
                  return (
                    <tr
                      key={m.mode}
                      className={isBest ? "bg-emerald-500/5 text-emerald-100" : "text-slate-300"}
                    >
                      <td className="py-3 pr-4 font-sans font-semibold">
                        <span className="inline-flex items-center gap-1.5">
                          {isBest && <Trophy className="h-3.5 w-3.5 text-emerald-400" />}
                          {m.mode}
                          {m.guardrail_enabled && (
                            <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                              +Guardrail
                            </span>
                          )}
                        </span>
                      </td>
                      <td className="py-3 px-3">{(m.recall_at_3 * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3">{(m.recall_at_5 * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3">{m.mrr.toFixed(3)}</td>
                      <td className="py-3 px-3">{m.ndcg_at_5.toFixed(3)}</td>
                      <td className="py-3 px-3">{(m.faithfulness * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3">{(m.abstention_accuracy * 100).toFixed(1)}%</td>
                      <td className="py-3 px-3">
                        {(m.hallucination_catch_rate * 100).toFixed(1)}%
                      </td>
                      <td className="py-3 pl-3 text-right">
                        {m.mean_latency_ms.toFixed(1)} / {m.p95_latency_ms.toFixed(1)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
