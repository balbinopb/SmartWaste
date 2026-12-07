"use client";

/* eslint-disable @next/next/no-img-element */

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { ArrowDown, ArrowUpRight } from "lucide-react";
import { fetchHealth, getApiBaseUrl } from "@/lib/api";
import { SAMPLE_SCENES, type HistoryEntry, type ServerState } from "@/lib/types";
import { InteractivePlayground } from "@/components/InteractivePlayground";
import { Navbar } from "@/components/Navbar";
import { ResearchSections } from "@/components/ResearchSections";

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
    <div id="top" className="min-h-screen bg-ds-canvas text-ds-ink">
      <Navbar serverState={serverState} onRetryHealth={handleRetryHealth} />

      <main className="mx-auto max-w-7xl px-4 sm:px-8">
        {/* Editorial Research Hero + Visual Showcase Strip */}
        <section className="pb-12 pt-12 sm:pb-16 sm:pt-16">
          <div className="grid items-end gap-10 lg:grid-cols-[1.25fr_0.95fr]">
            <div>
              <p className="font-mono-label text-xs uppercase text-ds-deep-green">
                Object Detection Research · TACO 6-Class · YOLOv8n
              </p>
              <h1 className="mt-4 font-display text-4xl font-normal leading-[1.02] tracking-[-0.03em] text-ds-cohere-black sm:text-6xl lg:text-[68px]">
                Detect and audit real-world waste in a single pass.
              </h1>
              <p className="mt-6 max-w-2xl text-base leading-relaxed text-ds-body-muted sm:text-lg">
                SmartWaste AI pairs a fine-tuned YOLOv8n object detector with an interactive
                browser canvas — hover individual trash items, toggle waste classes live,
                and export structured cleanup reports.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-6">
                <a
                  href="#playground"
                  className="inline-flex items-center gap-2 rounded-ds-pill bg-ds-primary px-6 py-3 text-sm font-medium text-ds-on-primary transition-opacity hover:opacity-90"
                >
                  Try Live Playground
                  <ArrowDown className="h-4 w-4" />
                </a>
                <a
                  href="#architecture"
                  className="inline-flex items-center gap-1.5 border-b border-ds-ink pb-0.5 text-sm font-medium text-ds-ink transition-opacity hover:opacity-70"
                >
                  Explore Architecture
                </a>
                <a
                  href={`${getApiBaseUrl()}/docs`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-sm text-ds-action-blue underline-offset-4 hover:underline"
                >
                  OpenAPI Docs
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </a>
              </div>
            </div>

            {/* SAM3 / Cohere Hero Media Composition */}
            <a
              href="#playground"
              className="group grid grid-cols-2 gap-3"
              aria-label="Jump to interactive waste detection playground"
            >
              {SAMPLE_SCENES.slice(0, 2).map((scene, idx) => (
                <div
                  key={scene.id}
                  className="relative overflow-hidden rounded-ds-lg border border-ds-hairline bg-ds-soft-stone"
                >
                  <div className="aspect-[4/3] overflow-hidden">
                    <img
                      src={scene.path}
                      alt={scene.title}
                      className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-105"
                    />
                  </div>
                  <div className="flex items-center justify-between bg-ds-primary px-3.5 py-2.5 text-xs text-white">
                    <span className="truncate font-medium">{scene.title}</span>
                    <span className="font-mono text-[10px] text-ds-pale-green">
                      {idx === 0 ? "LIVE DEMO" : "TEST SCENE"}
                    </span>
                  </div>
                </div>
              ))}
            </a>
          </div>

          {/* Quiet Research Metadata Strip */}
          <div className="mt-12 grid grid-cols-2 gap-6 border-t border-ds-hairline pt-6 text-xs sm:grid-cols-4">
            <div>
              <div className="font-mono-label uppercase text-ds-muted">Detector</div>
              <div className="mt-1 text-sm text-ds-cohere-black">YOLOv8n · 640px</div>
            </div>
            <div>
              <div className="font-mono-label uppercase text-ds-muted">Dataset</div>
              <div className="mt-1 text-sm text-ds-cohere-black">TACO (60 → 6 classes)</div>
            </div>
            <div>
              <div className="font-mono-label uppercase text-ds-muted">Inference API</div>
              <div className="mt-1 text-sm text-ds-cohere-black">
                Hugging Face Spaces · ~35 ms
              </div>
            </div>
            <div>
              <div className="font-mono-label uppercase text-ds-muted">Exports</div>
              <div className="mt-1 text-sm text-ds-cohere-black">
                Annotated PNG · CSV · JSON
              </div>
            </div>
          </div>
        </section>

        {/* Centerpiece Live Playground */}
        <InteractivePlayground
          serverState={serverState}
          onAddHistory={handleAddHistory}
        />

        {/* Research Portfolio Sections */}
        <div className="py-24">
          <ResearchSections history={history} onClearHistory={handleClearHistory} />
        </div>
      </main>

      {/* Dark Editorial Footer */}
      <footer className="bg-ds-primary text-ds-on-dark">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-8 px-4 py-14 sm:flex-row sm:items-end sm:px-8">
          <div>
            <p className="font-mono-label text-xs uppercase text-ds-coral">
              SmartWaste AI · Computer Vision 2026
            </p>
            <h2 className="mt-2 font-display text-2xl font-normal text-white sm:text-3xl">
              Built for accessible waste auditing.
            </h2>
            <p className="mt-2 text-xs text-ds-muted">
              Balbino Pedro Baptista · Maliki Kadafa Tsaqif · Almer Akbar Alqifari — Telkom
              University
            </p>
          </div>

          <div className="flex flex-wrap gap-6 text-xs text-ds-muted">
            <a
              href="https://github.com/balbinopb/SmartWaste"
              target="_blank"
              rel="noreferrer"
              className="hover:text-white"
            >
              GitHub Repo ↗
            </a>
            <a
              href={`${getApiBaseUrl()}/health`}
              target="_blank"
              rel="noreferrer"
              className="hover:text-white"
            >
              API Health ↗
            </a>
            <a
              href={`${getApiBaseUrl()}/docs`}
              target="_blank"
              rel="noreferrer"
              className="hover:text-white"
            >
              Swagger Docs ↗
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
