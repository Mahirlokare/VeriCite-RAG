import { BarChart3, BookOpen, Cpu, FileSearch, ShieldCheck } from "lucide-react";
import type { HealthResponse } from "../types";

export type ActiveTab = "query" | "corpus" | "eval" | "architecture";

interface NavigationProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthResponse | null;
}

const NAV_ITEMS: {
  id: ActiveTab;
  label: string;
  shortLabel: string;
  description: string;
  icon: typeof FileSearch;
}[] = [
  {
    id: "query",
    label: "Verify & Ask",
    shortLabel: "Verify",
    description: "Grounded QA & NLI audit",
    icon: FileSearch,
  },
  {
    id: "corpus",
    label: "Corpus Library",
    shortLabel: "Corpus",
    description: "Indexed docs & chunks",
    icon: BookOpen,
  },
  {
    id: "eval",
    label: "Evaluation Suite",
    shortLabel: "Eval",
    description: "4-mode IR ablation",
    icon: BarChart3,
  },
  {
    id: "architecture",
    label: "System & Audit",
    shortLabel: "System",
    description: "Pipeline & query log",
    icon: Cpu,
  },
];

function BrandMark() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-accent text-white">
        <ShieldCheck className="h-4.5 w-4.5" strokeWidth={2} aria-hidden="true" />
      </div>
      <div className="min-w-0 leading-tight">
        <div className="font-serif text-[17px] font-semibold tracking-[-0.015em] text-ink">
          VeriCite
        </div>
        <div className="text-[11px] text-ink-muted">Citation Verification</div>
      </div>
    </div>
  );
}

export function Header({ activeTab, onTabChange, health }: NavigationProps) {
  return (
    <>
      {/* Desktop Left Workspace Rail */}
      <aside
        aria-label="Primary workspace sidebar"
        className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:flex lg:w-[240px] lg:flex-col lg:border-r lg:border-hairline lg:bg-subtle"
      >
        <div className="border-b border-hairline px-5 py-5">
          <BrandMark />
        </div>

        <nav aria-label="Workspace" className="flex-1 space-y-1 px-3 py-4">
          <div className="px-2.5 pb-1.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-ink-muted">
            Workspace
          </div>
          {NAV_ITEMS.map(({ id, label, description, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                aria-current={active ? "page" : undefined}
                className={`group relative flex w-full items-start gap-2.5 rounded-md px-2.5 py-2 text-left transition-colors ${
                  active
                    ? "bg-surface text-ink shadow-card ring-1 ring-hairline"
                    : "text-ink-secondary hover:bg-canvas hover:text-ink"
                }`}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-y-1.5 left-0 w-[2.5px] rounded-r bg-accent"
                  />
                )}
                <Icon
                  className={`mt-0.5 h-4 w-4 shrink-0 ${
                    active ? "text-accent" : "text-ink-muted group-hover:text-ink-secondary"
                  }`}
                  aria-hidden="true"
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-[13px] font-medium">{label}</span>
                    {id === "corpus" && health && (
                      <span className="tabular-nums rounded bg-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-secondary">
                        {health.doc_count}
                      </span>
                    )}
                  </div>
                  <p className="truncate text-[11px] text-ink-muted">{description}</p>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-hairline px-4 py-4">
          <div className="text-[10px] font-semibold uppercase tracking-[0.08em] text-ink-muted">
            Runtime Status
          </div>
          {health ? (
            <div className="mt-2 space-y-1.5 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-medium text-ink">
                  <span className="h-2 w-2 rounded-full bg-supported" aria-hidden="true" />
                  Ready
                </span>
                <span className="font-mono text-[10px] text-ink-muted">
                  v{health.version}
                </span>
              </div>
              <div className="tabular-nums text-[11px] text-ink-secondary">
                {health.doc_count} docs &middot; {health.chunk_count} indexed chunks
              </div>
              <div className="truncate rounded border border-hairline bg-canvas px-2 py-1 font-mono text-[10px] text-ink-secondary" title={health.backends.nli}>
                NLI: {health.backends.nli}
              </div>
            </div>
          ) : (
            <div className="mt-2 flex items-center gap-2 text-xs text-ink-muted">
              <span className="h-2 w-2 rounded-full bg-unsupported" aria-hidden="true" />
              Connecting to API...
            </div>
          )}
        </div>
      </aside>

      {/* Mobile & Tablet Top Bar + Horizontal Tab Strip */}
      <header className="sticky top-0 z-30 border-b border-hairline bg-canvas/95 backdrop-blur-sm lg:hidden">
        <div className="flex items-center justify-between gap-3 px-4 py-3">
          <BrandMark />
          <div className="flex items-center gap-2 text-[11px] text-ink-secondary">
            <span
              className={`h-2 w-2 rounded-full ${health ? "bg-supported" : "bg-unsupported"}`}
              aria-hidden="true"
            />
            {health ? (
              <span className="tabular-nums font-mono">
                {health.doc_count}d / {health.chunk_count}c
              </span>
            ) : (
              <span>Connecting</span>
            )}
          </div>
        </div>

        <nav
          aria-label="Workspace"
          className="no-scrollbar flex items-center gap-1 overflow-x-auto border-t border-hairline px-3 py-1.5"
        >
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                aria-current={active ? "page" : undefined}
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? "bg-surface text-accent ring-1 ring-hairline shadow-card"
                    : "text-ink-secondary hover:bg-subtle hover:text-ink"
                }`}
              >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>
      </header>
    </>
  );
}
