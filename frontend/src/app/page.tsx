"use client";

/* eslint-disable @next/next/no-img-element */

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { ArrowDown, ArrowUpRight } from "lucide-react";
import { fetchHealth, getApiBaseUrl } from "@/lib/api";
import { SAMPLE_SCENES, type HistoryEntry, type ServerState } from "@/lib/types";
import { InteractivePlayground } from "@/components/InteractivePlayground";
import { Navbar } from "@/components/Navbar";
import { ResearchSections } from "@/components/ResearchSections";
import { ScrollRevealObserver } from "@/components/ScrollRevealObserver";
import { SmartWasteLogo } from "@/components/SmartWasteLogo";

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
  const [undoSnapshot, setUndoSnapshot] = useState<HistoryEntry[] | null>(null);

  const history = useSyncExternalStore(
    subscribeHistory,
    getHistorySnapshot,
    getServerHistorySnapshot
  );

  const handleAddHistory = useCallback((entry: HistoryEntry) => {
    setUndoSnapshot(null);
    const current = getHistorySnapshot();
    writeHistory([entry, ...current]);
  }, []);

  const handleClearHistory = useCallback(() => {
    const current = getHistorySnapshot();
    if (current.length > 0) {
      setUndoSnapshot(current);
    }
    writeHistory([]);
  }, []);

  const handleUndoClearHistory = useCallback(() => {
    if (undoSnapshot && undoSnapshot.length > 0) {
      writeHistory(undoSnapshot);
    }
    setUndoSnapshot(null);
  }, [undoSnapshot]);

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

  const isPreviewModel =
    serverState.kind === "ready" && serverState.health.runtime === "ultralytics-preview";

  return (
    <div id="top" className="min-h-dvh bg-ds-canvas text-ds-ink">
      <ScrollRevealObserver />
      <Navbar serverState={serverState} onRetryHealth={handleRetryHealth} />

      <main id="main-content" className="mx-auto max-w-7xl px-4 sm:px-8">
        {/* Editorial Research Hero + Visual Showcase Strip */}
        <section className="pb-16 pt-14 sm:pb-24 sm:pt-20">
          <div className="grid items-end gap-12 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,0.95fr)]">
            <div>
              <div className="hero-stagger">
                <p className="font-mono-label text-xs uppercase text-ds-deep-green">
                  Telkom University · YOLO11s · TACO 6-Class
                </p>
                <h1 className="mt-4 font-display text-4xl font-normal leading-[1.02] tracking-[-0.03em] text-ds-cohere-black sm:text-6xl lg:text-[68px]">
                  Detect and audit real-world waste in a single pass.
                </h1>
              </div>

              <div className="hero-stagger hero-stagger-2">
                <p className="mt-6 max-w-xl text-base leading-relaxed text-ds-body-muted sm:text-lg">
                  Fine-tuned YOLO11s waste detection at 800×800 paired with an interactive browser
                  canvas — isolate trash classes live and export structured reports.
                </p>

                <div className="mt-9 flex flex-wrap items-center gap-6">
                  <a
                    href="#playground"
                    className="inline-flex items-center gap-2 rounded-ds-pill bg-ds-primary ps-6 pe-5 py-3 text-sm font-medium text-ds-on-primary transition-[scale,opacity] duration-150 ease-out hover:opacity-90 not-disabled:active:scale-[0.96]"
                  >
                    Try Live Playground
                    <ArrowDown
                      className="h-4 w-4 shrink-0"
                      strokeWidth={2}
                      absoluteStrokeWidth
                      aria-hidden="true"
                    />
                  </a>
                  <a
                    href="#architecture"
                    className="inline-flex items-center gap-1.5 border-b border-ds-ink pb-0.5 text-sm font-medium text-ds-ink transition-opacity duration-150 ease-out hover:opacity-70"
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
                    <ArrowUpRight
                      className="h-3.5 w-3.5 shrink-0"
                      strokeWidth={1.5}
                      absoluteStrokeWidth
                      aria-hidden="true"
                    />
                  </a>
                </div>
              </div>
            </div>

            {/* SAM3 / Cohere Hero Media Composition */}
            <a
              href="#playground"
              className="hero-stagger hero-stagger-3 group grid grid-cols-1 gap-3 min-[420px]:grid-cols-2"
              aria-label="Jump to interactive waste detection playground"
            >
              {SAMPLE_SCENES.slice(0, 2).map((scene, idx) => (
                <div
                  key={scene.id}
                  className="relative overflow-hidden rounded-ds-lg bg-ds-soft-stone outline outline-1 -outline-offset-1 outline-black/10"
                >
                  <div className="aspect-[4/3] overflow-hidden">
                    <img
                      src={scene.path}
                      alt={scene.title}
                      className="h-full w-full object-cover motion-safe:transition-transform motion-safe:duration-200 motion-safe:ease-out motion-safe:group-hover:scale-[1.03]"
                    />
                  </div>
                  <div className="flex items-center justify-between gap-2 bg-ds-primary px-3.5 py-2.5 text-xs text-white">
                    <span className="min-w-0 font-medium leading-snug">{scene.title}</span>
                    <span className="shrink-0 font-mono text-xs text-ds-pale-green">
                      {idx === 0 ? "LIVE" : "SAMPLE"}
                    </span>
                  </div>
                </div>
              ))}
            </a>
          </div>
        </section>

        {/* Centerpiece Live Playground */}
        <InteractivePlayground
          serverState={serverState}
          onAddHistory={handleAddHistory}
        />

        {/* Research Portfolio Sections */}
        <div className="py-28 sm:py-36">
          <ResearchSections
            history={history}
            isPreviewModel={isPreviewModel}
            canUndoClear={undoSnapshot !== null}
            onClearHistory={handleClearHistory}
            onUndoClearHistory={handleUndoClearHistory}
          />
        </div>
      </main>

      {/* Dark Editorial Footer */}
      <footer className="relative overflow-hidden bg-ds-primary text-ds-on-dark">
        <SmartWasteLogo
          tone="dark"
          className="scroll-watermark pointer-events-none absolute -bottom-20 -end-12 h-80 w-80 opacity-[0.08]"
        />
        <div className="scroll-reveal relative mx-auto flex max-w-7xl flex-col justify-between gap-8 px-4 py-16 sm:flex-row sm:items-end sm:px-8">
          <div>
            <div className="flex items-center gap-2.5">
              <SmartWasteLogo tone="dark" className="h-7 w-7 shrink-0" />
              <p className="font-mono-label text-xs uppercase text-ds-pale-green">
                SmartWaste AI · Computer Vision 2026
              </p>
            </div>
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
              className="inline-flex items-center gap-1 hover:text-white"
            >
              GitHub Repo
              <ArrowUpRight
                className="h-3.5 w-3.5 shrink-0"
                strokeWidth={1.5}
                absoluteStrokeWidth
                aria-hidden="true"
              />
            </a>
            <a
              href={`${getApiBaseUrl()}/health`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 hover:text-white"
            >
              API Health
              <ArrowUpRight
                className="h-3.5 w-3.5 shrink-0"
                strokeWidth={1.5}
                absoluteStrokeWidth
                aria-hidden="true"
              />
            </a>
            <a
              href={`${getApiBaseUrl()}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 hover:text-white"
            >
              Swagger Docs
              <ArrowUpRight
                className="h-3.5 w-3.5 shrink-0"
                strokeWidth={1.5}
                absoluteStrokeWidth
                aria-hidden="true"
              />
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
