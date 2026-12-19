import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { ArchitectureView } from "./components/ArchitectureView";
import { CorpusManager } from "./components/CorpusManager";
import { EvalDashboard } from "./components/EvalDashboard";
import { Header, type ActiveTab } from "./components/Header";
import { QueryWorkspace } from "./components/QueryWorkspace";
import type { HealthResponse } from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("query");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const refreshHealth = useCallback(() => {
    api
      .getHealth()
      .then(setHealth)
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <Header activeTab={activeTab} onTabChange={setActiveTab} health={health} />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {activeTab === "query" && (
          <QueryWorkspace onQueryCompleted={refreshHealth} />
        )}
        {activeTab === "corpus" && (
          <CorpusManager onCorpusUpdated={refreshHealth} />
        )}
        {activeTab === "eval" && <EvalDashboard />}
        {activeTab === "architecture" && <ArchitectureView health={health} />}
      </main>
    </div>
  );
}

export default App;
