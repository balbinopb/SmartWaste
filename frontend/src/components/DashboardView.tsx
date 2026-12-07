"use client";

import { ArrowRight, Trash2 } from "lucide-react";
import {
  getClassMeta,
  summarizeDetections,
  WASTE_CLASSES,
  type HistoryEntry,
} from "@/lib/types";

interface DashboardViewProps {
  history: HistoryEntry[];
  onStartDetect: () => void;
  onClearHistory: () => void;
}

export function DashboardView({
  history,
  onStartDetect,
  onClearHistory,
}: DashboardViewProps) {
  const allDetections = history.flatMap((entry) => entry.detections);
  const { counts, activeCategories } = summarizeDetections(allDetections);
  const maxCount = Math.max(1, ...Object.values(counts));
  const latest = history[0];

  return (
    <div className="space-y-6">
      <section className="relative overflow-hidden rounded-[22px] border border-[#dcebe0] bg-gradient-to-br from-[#e5f4eb] via-[#f1f7ef] to-[#f8faf5] p-6 sm:p-8 shadow-sm">
        <div className="pointer-events-none absolute -right-12 -top-24 h-56 w-56 rounded-full border border-[#b9dac5] shadow-[0_0_0_24px_rgba(212,234,220,0.35),0_0_0_52px_rgba(212,234,220,0.18)]" />
        <p className="relative text-[11px] font-bold uppercase tracking-[0.14em] text-[#13845d]">
          Waste Intelligence Workspace
        </p>
        <h1 className="relative mt-1.5 text-2xl font-extrabold text-[#18352a] sm:text-3xl">
          See waste differently.
        </h1>
        <p className="relative mt-2 max-w-2xl text-sm leading-relaxed text-[#5c7166]">
          Detect, classify, and document visible litter items with a custom-trained YOLOv8n
          computer vision model. Export structured summaries to support campus and community
          cleanups.
        </p>
        <div className="relative mt-5 flex flex-wrap gap-3">
          <button
            type="button"
            onClick={onStartDetect}
            className="inline-flex items-center gap-2 rounded-xl bg-[#13845d] px-4 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-[#0d6949] transition-colors"
          >
            Start Waste Detection
            <ArrowRight className="h-4 w-4" />
          </button>
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClearHistory}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#d6e4da] bg-white/80 px-3.5 py-2.5 text-xs font-semibold text-[#5b6e64] hover:bg-white transition-colors"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear session history
            </button>
          )}
        </div>
      </section>

      {/* 4 Metrics */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[
          {
            label: "Objects detected",
            value: String(allDetections.length),
            note: "Across saved scans",
          },
          {
            label: "Categories found",
            value: String(activeCategories),
            note: "Of 6 supported classes",
          },
          {
            label: "Images processed",
            value: String(history.length),
            note: "Stored in this browser",
          },
          {
            label: "Latest scan",
            value: latest ? latest.timestamp : "—",
            note: latest ? `${latest.inferenceMs.toFixed(0)} ms inference` : "No scans yet",
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm"
          >
            <div className="text-xs font-semibold text-[#64736b]">{card.label}</div>
            <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
              {card.value}
            </div>
            <div className="mt-1 text-xs text-[#8a9992]">{card.note}</div>
          </div>
        ))}
      </section>

      <div className="grid gap-5 lg:grid-cols-[1.2fr_1fr]">
        {/* Category Overview */}
        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h2 className="text-sm font-bold text-[#18352a]">Waste category overview</h2>
          {allDetections.length === 0 ? (
            <div className="mt-4 rounded-xl border border-[#e5ece7] bg-[#f8fbf9] p-5 text-sm text-[#64736b]">
              Your category summary will appear here after the first image is analyzed.
            </div>
          ) : (
            <div className="mt-4 space-y-3">
              {WASTE_CLASSES.map((cls) => {
                const count = counts[cls] ?? 0;
                const meta = getClassMeta(cls);
                const pct = Math.round((count / maxCount) * 100);
                return (
                  <div key={cls}>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-[#18352a]">{meta.label}</span>
                      <span className="font-mono font-semibold text-[#64736b]">{count}</span>
                    </div>
                    <div className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-[#eef4f0]">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${pct}%`, backgroundColor: meta.color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Recent Activity */}
        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h2 className="text-sm font-bold text-[#18352a]">Recent activity</h2>
          {history.length === 0 ? (
            <div className="mt-4 rounded-xl border border-[#e5ece7] bg-[#f8fbf9] p-5 text-sm text-[#64736b]">
              No images processed yet. Start a detection to build your session overview.
            </div>
          ) : (
            <div className="mt-4 overflow-x-auto rounded-xl border border-[#e5ece7]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#f6f8f6] font-semibold uppercase tracking-wide text-[#64736b]">
                  <tr>
                    <th className="px-3 py-2">Image</th>
                    <th className="px-3 py-2">Objects</th>
                    <th className="px-3 py-2">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#eef3ef]">
                  {history.slice(0, 6).map((item) => (
                    <tr key={item.id}>
                      <td className="max-w-[160px] truncate px-3 py-2.5 font-medium text-[#18352a]">
                        {item.filename}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[#126846]">
                        {item.detections.length}
                      </td>
                      <td className="px-3 py-2.5 text-[#64736b]">{item.timestamp}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
