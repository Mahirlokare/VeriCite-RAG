import { useEffect, useState } from "react";
import { ArrowRight, Cpu, Database, Layers, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { HealthResponse, QueryHistoryItem } from "../types";

interface ArchitectureViewProps {
  health: HealthResponse | null;
}

const STAGES = [
  {
    step: "01",
    title: "Structure-Aware Ingestion",
    detail: "PDF/MD/TXT section parsing + sentence-boundary chunking (200w, 40w overlap)",
    icon: Database,
  },
  {
    step: "02",
    title: "Hybrid RRF Retrieval",
    detail: "BM25Okapi lexical index + Dense cosine vectors fused via 1/(60 + rank)",
    icon: Layers,
  },
  {
    step: "03",
    title: "Cross-Encoder Reranking",
    detail: "Stage-2 joint [query, passage] scoring over top-15 RRF candidates",
    icon: Cpu,
  },
  {
    step: "04",
    title: "Claim NLI & Guardrail",
    detail: "Atomic claim split + NLI entailment/contradiction + targeted re-retrieval",
    icon: ShieldCheck,
  },
];

export function ArchitectureView({ health }: ArchitectureViewProps) {
  const [history, setHistory] = useState<QueryHistoryItem[]>([]);

  useEffect(() => {
    api
      .getHistory()
      .then(setHistory)
      .catch(() => {});
  }, []);

  return (
    <div className="space-y-6">
      {/* Pipeline Flow */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <h3 className="mb-4 text-sm font-semibold text-white">
          VeriCite End-to-End Verification Pipeline
        </h3>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
          {STAGES.map((st, idx) => {
            const Icon = st.icon;
            return (
              <div
                key={st.step}
                className="relative rounded-xl border border-slate-800 bg-slate-950/80 p-4"
              >
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-cyan-400">
                    STAGE {st.step}
                  </span>
                  <Icon className="h-4 w-4 text-emerald-400" />
                </div>
                <h4 className="text-xs font-semibold text-white">{st.title}</h4>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
                  {st.detail}
                </p>
                {idx < STAGES.length - 1 && (
                  <ArrowRight className="absolute -right-2.5 top-1/2 hidden h-4 w-4 -translate-y-1/2 text-slate-600 md:block" />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Active ML Backends */}
      {health && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">
            Active Runtime Backends & Telemetry
          </h3>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(health.backends).map(([role, name]) => (
              <div
                key={role}
                className="rounded-xl border border-slate-800 bg-slate-950/75 p-3"
              >
                <div className="text-[11px] uppercase tracking-wider text-slate-400">
                  {role.replace("_", " ")}
                </div>
                <div className="mt-1 truncate font-mono text-xs font-semibold text-cyan-300">
                  {name}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Recent Query Audit Log */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <h3 className="mb-3 text-sm font-semibold text-white">
          Recent Query Verification Log ({history.length})
        </h3>
        {history.length === 0 ? (
          <p className="text-xs text-slate-400">
            Run a query in the Verify & Ask tab to populate live audit telemetry.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <th className="py-2 pr-4">Query</th>
                  <th className="py-2 px-3">Mode</th>
                  <th className="py-2 px-3">Raw Faith</th>
                  <th className="py-2 px-3">Guarded Faith</th>
                  <th className="py-2 px-3">Claims (S/U/C)</th>
                  <th className="py-2 pl-3 text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {history.map((item, i) => (
                  <tr key={`${item.timestamp}-${i}`} className="text-slate-300">
                    <td className="max-w-md truncate py-2.5 pr-4">{item.query}</td>
                    <td className="py-2.5 px-3 font-mono text-cyan-300">
                      {item.retrieval_mode}
                    </td>
                    <td className="py-2.5 px-3 font-mono">
                      {(item.raw_faithfulness * 100).toFixed(0)}%
                    </td>
                    <td className="py-2.5 px-3 font-mono text-emerald-300">
                      {(item.guarded_faithfulness * 100).toFixed(0)}%
                    </td>
                    <td className="py-2.5 px-3 font-mono">
                      {item.claim_counts.supported ?? 0}/
                      {item.claim_counts.unsupported ?? 0}/
                      {item.claim_counts.contradicted ?? 0}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-mono">
                      {item.total_ms.toFixed(1)}ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
