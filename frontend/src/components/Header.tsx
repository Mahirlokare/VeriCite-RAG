import { ShieldCheck, FileText, BarChart3, Cpu, Sparkles } from "lucide-react";
import type { HealthResponse } from "../types";

export type ActiveTab = "query" | "corpus" | "eval" | "architecture";

interface HeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthResponse | null;
}

const TABS: { id: ActiveTab; label: string; icon: typeof ShieldCheck }[] = [
  { id: "query", label: "Verify & Ask", icon: Sparkles },
  { id: "corpus", label: "Corpus & Chunks", icon: FileText },
  { id: "eval", label: "Eval & Ablations", icon: BarChart3 },
  { id: "architecture", label: "Architecture", icon: Cpu },
];

export function Header({ activeTab, onTabChange, health }: HeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-cyan-500 text-slate-950 shadow-lg shadow-emerald-500/20">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-white">VeriCite</h1>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                v{health?.version ?? "0.1.0"}
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Hybrid RAG &bull; Claim-Level NLI Guardrails &bull; IR Evaluation
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/70 p-1">
          {TABS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
                  active
                    ? "bg-emerald-500/15 text-emerald-300 shadow-sm ring-1 ring-emerald-500/30"
                    : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="hidden items-center gap-2 text-xs lg:flex">
          {health ? (
            <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              <span className="text-slate-300">
                {health.doc_count} docs &middot; {health.chunk_count} chunks
              </span>
              <span className="text-slate-600">|</span>
              <span className="font-mono text-[11px] text-cyan-300">
                {health.backends.nli}
              </span>
            </div>
          ) : (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-amber-300">
              Connecting API...
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
