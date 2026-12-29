import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { ArchitectureView } from "./components/ArchitectureView";
import { CorpusManager } from "./components/CorpusManager";
import { EvalDashboard } from "./components/EvalDashboard";
import { Header, type ActiveTab } from "./components/Header";
import { QueryWorkspace } from "./components/QueryWorkspace";
import { Alert, type AlertVariant } from "./components/ui/Alert";
import type { HealthResponse } from "./types";

interface ToastMessage {
  id: number;
  variant: AlertVariant;
  text: string;
}

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("query");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [toast, setToast] = useState<ToastMessage | null>(null);

  const refreshHealth = useCallback(() => {
    api
      .getHealth()
      .then(setHealth)
      .catch(() => {});
  }, []);

  const notify = useCallback((text: string, variant: AlertVariant = "success") => {
    const id = Date.now();
    setToast({ id, variant, text });
    window.setTimeout(() => {
      setToast((prev) => (prev?.id === id ? null : prev));
    }, 4000);
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  return (
    <div className="min-h-screen bg-canvas text-ink">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-accent focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-white"
      >
        Skip to main content
      </a>

      <Header activeTab={activeTab} onTabChange={setActiveTab} health={health} />

      <div className="lg:pl-[240px]">
        <main
          id="main-content"
          tabIndex={-1}
          className="mx-auto max-w-[1220px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8 focus:outline-none"
        >
          {activeTab === "query" && (
            <QueryWorkspace onQueryCompleted={refreshHealth} onNotify={notify} />
          )}
          {activeTab === "corpus" && (
            <CorpusManager onCorpusUpdated={refreshHealth} onNotify={notify} />
          )}
          {activeTab === "eval" && <EvalDashboard onNotify={notify} />}
          {activeTab === "architecture" && <ArchitectureView health={health} />}
        </main>
      </div>

      {/* Global Toast Feedback */}
      {toast && (
        <div
          aria-live="polite"
          className="fixed bottom-5 right-5 z-50 w-[min(360px,calc(100vw-2.5rem))]"
        >
          <Alert
            variant={toast.variant}
            onDismiss={() => setToast(null)}
            className="shadow-popover"
          >
            {toast.text}
          </Alert>
        </div>
      )}
    </div>
  );
}

export default App;
