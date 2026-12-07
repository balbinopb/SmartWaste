"use client";

import {
  BarChart3,
  Info,
  LayoutDashboard,
  Leaf,
  RefreshCw,
  ScanSearch,
} from "lucide-react";
import type { ServerState } from "@/lib/types";

export type NavTab = "dashboard" | "detect" | "analytics" | "about";

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  serverState: ServerState;
  onRetryHealth: () => void;
}

const NAV_ITEMS: { id: NavTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "detect", label: "Waste Detection", icon: ScanSearch },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "about", label: "About & Model", icon: Info },
];

function StatusBadge({
  serverState,
  onRetry,
}: {
  serverState: ServerState;
  onRetry: () => void;
}) {
  let dotClass = "bg-slate-400";
  let title = "Checking API…";
  let detail = "Connecting to Hugging Face Space";

  if (serverState.kind === "ready") {
    dotClass = "bg-emerald-500 ring-4 ring-emerald-100";
    title = "AI Engine Ready";
    detail = `${serverState.health.model} (${serverState.health.runtime ?? "cpu"})`;
  } else if (serverState.kind === "model_missing") {
    dotClass = "bg-amber-500 ring-4 ring-amber-100";
    title = "Checkpoint Missing";
    detail = "API online · add best.onnx / best.pt";
  } else if (serverState.kind === "waking") {
    dotClass = "bg-amber-400 animate-pulse ring-4 ring-amber-100";
    title = "Waking AI Server…";
    detail = `HF Space cold start (attempt ${serverState.attempt})`;
  } else if (serverState.kind === "offline") {
    dotClass = "bg-rose-500 ring-4 ring-rose-100";
    title = "API Offline";
    detail = "Check NEXT_PUBLIC_API_URL";
  }

  return (
    <div className="rounded-xl border border-[#e5ece7] bg-[#f8fbf9] p-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${dotClass}`} />
          <span className="truncate text-xs font-semibold text-[#18352a]">{title}</span>
        </div>
        <button
          type="button"
          onClick={onRetry}
          title="Refresh backend status"
          className="rounded-md p-1 text-[#64736b] hover:bg-[#e5f4eb] hover:text-[#13845d] transition-colors"
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      </div>
      <p className="mt-1 truncate text-[11px] text-[#64736b]">{detail}</p>
    </div>
  );
}

export function Sidebar({
  activeTab,
  onSelectTab,
  serverState,
  onRetryHealth,
}: SidebarProps) {
  return (
    <>
      {/* Mobile Header */}
      <header className="sticky top-0 z-20 flex flex-col gap-3 border-b border-[#e5ece7] bg-white/95 px-4 py-3 backdrop-blur md:hidden">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#e5f4eb] text-[#13845d]">
              <Leaf className="h-4 w-4" />
            </span>
            <span className="font-display text-base font-extrabold text-[#18352a]">
              Smart<span className="text-[#13845d]">Waste</span>
            </span>
          </div>
          <button
            type="button"
            onClick={onRetryHealth}
            className="inline-flex items-center gap-1.5 rounded-full border border-[#e5ece7] bg-[#f8fbf9] px-2.5 py-1 text-[11px] font-medium text-[#18352a]"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                serverState.kind === "ready"
                  ? "bg-emerald-500"
                  : serverState.kind === "offline"
                    ? "bg-rose-500"
                    : "bg-amber-500"
              }`}
            />
            {serverState.kind === "ready"
              ? "Ready"
              : serverState.kind === "model_missing"
                ? "No Model"
                : serverState.kind === "waking"
                  ? "Waking…"
                  : "Offline"}
          </button>
        </div>
        <nav className="grid grid-cols-4 gap-1" aria-label="Main navigation">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onSelectTab(id)}
                className={`flex flex-col items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium transition-colors ${
                  active
                    ? "bg-[#e7f4ec] text-[#126846]"
                    : "text-[#64736b] hover:bg-[#f0f6f2]"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span className="truncate">{label.split(" ")[0]}</span>
              </button>
            );
          })}
        </nav>
      </header>

      {/* Desktop Sidebar */}
      <aside className="hidden md:flex md:w-64 md:shrink-0 md:flex-col md:justify-between md:border-r md:border-[#e5ece7] md:bg-white md:p-5">
        <div>
          <div className="flex items-center gap-2.5 px-1">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#e5f4eb] text-[#13845d]">
              <Leaf className="h-5 w-5" />
            </span>
            <div>
              <div className="font-display text-lg font-extrabold leading-tight text-[#18352a]">
                Smart<span className="text-[#13845d]">Waste</span>
              </div>
              <div className="text-[11px] text-[#7c8a83]">Waste Intelligence AI</div>
            </div>
          </div>

          <div className="mt-7 px-2 text-[10px] font-bold uppercase tracking-[0.14em] text-[#94a29b]">
            Workspace
          </div>
          <nav className="mt-2 space-y-1" aria-label="Sidebar navigation">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onSelectTab(id)}
                  className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors ${
                    active
                      ? "border border-[#dcece1] bg-[#e7f4ec] text-[#126846]"
                      : "border border-transparent text-[#64736b] hover:bg-[#f0f6f2] hover:text-[#18352a]"
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <StatusBadge serverState={serverState} onRetry={onRetryHealth} />
      </aside>
    </>
  );
}
