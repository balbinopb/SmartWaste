"use client";

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { fetchHealth } from "@/lib/api";
import type { HistoryEntry, ServerState } from "@/lib/types";
import { AboutView } from "@/components/AboutView";
import { AnalyticsView } from "@/components/AnalyticsView";
import { DashboardView } from "@/components/DashboardView";
import { DetectView } from "@/components/DetectView";
import { Sidebar, type NavTab } from "@/components/Sidebar";

const HISTORY_STORAGE_KEY = "smartwaste_history_v1";
const EMPTY_HISTORY: HistoryEntry[] = [];

const historyListeners = new Set<() => void>();
let cachedRawHistory: string | null = null;
let cachedParsedHistory: HistoryEntry[] = EMPTY_HISTORY;

function subscribeHistory(listener: () => void) {
  historyListeners.add(listener);
  const onStorage = (e: StorageEvent) => {
    if (e.key === HISTORY_STORAGE_KEY) listener();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    historyListeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

function getHistorySnapshot(): HistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (raw === cachedRawHistory) return cachedParsedHistory;
    cachedRawHistory = raw;
    if (!raw) {
      cachedParsedHistory = EMPTY_HISTORY;
      return cachedParsedHistory;
    }
    const parsed = JSON.parse(raw) as unknown;
    cachedParsedHistory = Array.isArray(parsed) ? (parsed as HistoryEntry[]) : EMPTY_HISTORY;
    return cachedParsedHistory;
  } catch {
    return EMPTY_HISTORY;
  }
}

function getServerHistorySnapshot(): HistoryEntry[] {
  return EMPTY_HISTORY;
}

function writeHistory(next: HistoryEntry[]) {
  const trimmed = next.slice(0, 50);
  try {
    const serialized = JSON.stringify(trimmed);
    window.localStorage.setItem(HISTORY_STORAGE_KEY, serialized);
    cachedRawHistory = serialized;
    cachedParsedHistory = trimmed;
  } catch {
    cachedParsedHistory = trimmed;
  }
  historyListeners.forEach((listener) => listener());
}

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<NavTab>("dashboard");
  const [serverState, setServerState] = useState<ServerState>({ kind: "checking" });
  const [healthCycle, setHealthCycle] = useState<number>(0);

  const history = useSyncExternalStore(
    subscribeHistory,
    getHistorySnapshot,
    getServerHistorySnapshot
  );

  const handleAddHistory = useCallback((entry: HistoryEntry) => {
    const current = getHistorySnapshot();
    writeHistory([entry, ...current]);
  }, []);

  const handleClearHistory = useCallback(() => {
    writeHistory([]);
  }, []);

  const handleRetryHealth = useCallback(() => {
    setServerState({ kind: "checking" });
    setHealthCycle((c) => c + 1);
  }, []);

  // Poll /health with gentle wakeup retries for Hugging Face Spaces 48h sleep
  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;
    const maxAttempts = healthCycle === 0 ? 3 : 2;

    async function poll() {
      for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        try {
          const health = await fetchHealth(controller.signal);
          if (cancelled) return;
          if (health.model_loaded) {
            setServerState({ kind: "ready", health });
          } else {
            setServerState({ kind: "model_missing", health });
          }
          return;
        } catch (err) {
          if (cancelled) return;
          const msg = err instanceof Error ? err.message : "Network error";
          if (attempt < maxAttempts) {
            setServerState({ kind: "waking", attempt, error: msg });
            await new Promise((r) => setTimeout(r, 3000 * attempt));
            if (cancelled) return;
          } else {
            setServerState({ kind: "offline", error: msg });
          }
        }
      }
    }

    void poll();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [healthCycle]);

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        serverState={serverState}
        onRetryHealth={handleRetryHealth}
      />

      <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-8 sm:py-8 lg:px-10">
        <div className="mx-auto max-w-6xl">
          {activeTab === "dashboard" && (
            <DashboardView
              history={history}
              onStartDetect={() => setActiveTab("detect")}
              onClearHistory={handleClearHistory}
            />
          )}
          {activeTab === "detect" && (
            <DetectView serverState={serverState} onAddHistory={handleAddHistory} />
          )}
          {activeTab === "analytics" && <AnalyticsView history={history} />}
          {activeTab === "about" && <AboutView />}
        </div>
      </main>
    </div>
  );
}
