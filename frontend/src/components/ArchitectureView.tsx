import { useEffect, useState } from "react";
import { Cpu, Database, Layers, ScrollText, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { HealthResponse, QueryHistoryItem } from "../types";
import { Badge } from "./ui/Badge";
import { EmptyState } from "./ui/EmptyState";

interface ArchitectureViewProps {
  health: HealthResponse | null;
}

const PIPELINE_STAGES = [
  {
    step: "01",
    title: "Structure-aware ingestion",
    detail:
      "Parses markdown headings and page boundaries into overlapping chunks (200 words target, 40-word overlap) without splitting sentences.",
    icon: Database,
  },
  {
    step: "02",
    title: "Hybrid RRF retrieval",
    detail:
      "Runs BM25Okapi lexical search alongside dense vector cosine similarity and fuses rankings with Reciprocal Rank Fusion (k = 60).",
    icon: Layers,
  },
  {
    step: "03",
    title: "Stage-2 reranking",
    detail:
      "Rescores the top-15 fused candidates using joint query-passage alignment (cross-encoder ONNX locally, lexical/numeric cross-scorer at edge).",
    icon: Cpu,
  },
  {
    step: "04",
    title: "Claim NLI & guardrail",
    detail:
      "Decomposes answers into atomic propositions, verifies entailment and numeric/negation consistency, re-retrieves weak claims, or abstains.",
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
    <div className="vc-enter space-y-6">
      {/* Page Header */}
      <div className="border-b border-hairline pb-5">
        <h1 className="font-serif text-[26px] font-semibold tracking-[-0.02em] text-ink sm:text-[30px]">
          System &amp; Audit Log
        </h1>
        <p className="mt-1 max-w-2xl text-sm text-ink-secondary">
          Architecture overview of the four-stage verification pipeline, currently active ML
          backends, and recent query verification telemetry.
        </p>
      </div>

      {/* Pipeline Architecture Steps */}
      <section aria-labelledby="pipeline-stages-heading">
        <h2
          id="pipeline-stages-heading"
          className="mb-3 text-xs font-semibold uppercase tracking-[0.06em] text-ink-muted"
        >
          Verification Pipeline
        </h2>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {PIPELINE_STAGES.map((stage) => {
            const Icon = stage.icon;
            return (
              <div
                key={stage.step}
                className="flex flex-col rounded-lg border border-hairline bg-surface p-4 shadow-card"
              >
                <div className="mb-3 flex items-center justify-between">
                  <span className="font-mono text-xs font-medium text-accent">
                    STAGE {stage.step}
                  </span>
                  <Icon className="h-4 w-4 text-ink-muted" aria-hidden="true" />
                </div>
                <h3 className="text-sm font-semibold text-ink">{stage.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-ink-secondary">
                  {stage.detail}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Active Runtime Backends */}
      {health && (
        <section
          aria-labelledby="runtime-backends-heading"
          className="rounded-lg border border-hairline bg-surface shadow-card"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
            <h2 id="runtime-backends-heading" className="text-sm font-semibold text-ink">
              Active Runtime Configuration
            </h2>
            <Badge variant="supported">Online &middot; v{health.version}</Badge>
          </div>
          <dl className="grid grid-cols-1 divide-y divide-hairline sm:grid-cols-2 sm:divide-y-0 sm:divide-x xl:grid-cols-4">
            {Object.entries(health.backends).map(([role, name]) => (
              <div key={role} className="px-5 py-3.5">
                <dt className="text-[11px] font-medium uppercase tracking-wide text-ink-muted">
                  {role.replace("_", " ")}
                </dt>
                <dd
                  className="mt-1 truncate font-mono text-xs font-medium text-ink"
                  title={name}
                >
                  {name}
                </dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      {/* Recent Query Verification Log */}
      <section
        aria-labelledby="audit-log-heading"
        className="rounded-lg border border-hairline bg-surface shadow-card"
      >
        <div className="flex items-center justify-between border-b border-hairline px-5 py-3.5">
          <h2 id="audit-log-heading" className="text-sm font-semibold text-ink">
            Recent Query Verification Log
          </h2>
          <span className="tabular-nums font-mono text-xs text-ink-muted">
            {history.length} entries
          </span>
        </div>

        {history.length === 0 ? (
          <div className="p-5">
            <EmptyState
              icon={<ScrollText className="h-5 w-5" aria-hidden="true" />}
              title="No queries recorded yet"
              description="Run a verification query from the Verify & Ask workspace to inspect faithfulness scores, claim verdicts, and latency telemetry here."
              className="border-0 py-8"
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead>
                <tr className="border-b border-hairline bg-subtle text-[11px] font-semibold uppercase tracking-[0.04em] text-ink-secondary">
                  <th className="py-2.5 pl-5 pr-4">Query</th>
                  <th className="py-2.5 px-3">Mode</th>
                  <th className="py-2.5 px-3 text-right">Raw Faith</th>
                  <th className="py-2.5 px-3 text-right">Guarded</th>
                  <th className="py-2.5 px-3 text-right">Claims (S/U/C)</th>
                  <th className="py-2.5 pl-3 pr-5 text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {history.map((item, i) => (
                  <tr key={`${item.timestamp}-${i}`} className="hover:bg-canvas">
                    <td className="max-w-md truncate py-3 pl-5 pr-4 text-ink">
                      {item.query}
                    </td>
                    <td className="py-3 px-3">
                      <Badge variant="neutral" className="font-mono">
                        {item.retrieval_mode}
                      </Badge>
                    </td>
                    <td className="tabular-nums py-3 px-3 text-right font-mono text-ink-secondary">
                      {(item.raw_faithfulness * 100).toFixed(0)}%
                    </td>
                    <td className="tabular-nums py-3 px-3 text-right font-mono font-medium text-supported">
                      {(item.guarded_faithfulness * 100).toFixed(0)}%
                    </td>
                    <td className="tabular-nums py-3 px-3 text-right font-mono text-ink-secondary">
                      {item.claim_counts.supported ?? 0}/
                      {item.claim_counts.unsupported ?? 0}/
                      {item.claim_counts.contradicted ?? 0}
                    </td>
                    <td className="tabular-nums py-3 pl-3 pr-5 text-right font-mono text-ink-muted">
                      {item.total_ms.toFixed(1)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
