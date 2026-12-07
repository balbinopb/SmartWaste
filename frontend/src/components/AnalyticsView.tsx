"use client";

import {
  getClassMeta,
  summarizeDetections,
  WASTE_CLASSES,
  type HistoryEntry,
} from "@/lib/types";

interface AnalyticsViewProps {
  history: HistoryEntry[];
}

export function AnalyticsView({ history }: AnalyticsViewProps) {
  const rows = history.flatMap((h) => h.detections);
  const { counts, averageConfidence } = summarizeDetections(rows);
  const avgInferenceMs =
    history.length > 0
      ? history.reduce((acc, h) => acc + h.inferenceMs, 0) / history.length
      : 0;

  const nonZeroClasses = WASTE_CLASSES.map((cls) => ({
    cls,
    count: counts[cls] ?? 0,
    meta: getClassMeta(cls),
  })).filter((item) => item.count > 0);

  const total = rows.length;
  const radius = 70;
  const circumference = 2 * Math.PI * radius;

  // Build SVG donut segments cleanly
  const segments = nonZeroClasses.reduce<
    { cls: string; count: number; color: string; label: string; dash: number; offset: number }[]
  >((acc, item) => {
    const prevUsed = acc.reduce((sum, s) => sum + s.dash, 0);
    const dash = total > 0 ? (item.count / total) * circumference : 0;
    acc.push({
      cls: item.cls,
      count: item.count,
      color: item.meta.color,
      label: item.meta.label,
      dash,
      offset: -prevUsed,
    });
    return acc;
  }, []);

  const maxCount = Math.max(1, ...Object.values(counts));

  return (
    <div className="space-y-6">
      <section className="relative overflow-hidden rounded-[22px] border border-[#dcebe0] bg-gradient-to-br from-[#e5f4eb] via-[#f1f7ef] to-[#f8faf5] p-6 sm:p-8 shadow-sm">
        <div className="pointer-events-none absolute -right-12 -top-24 h-56 w-56 rounded-full border border-[#b9dac5] shadow-[0_0_0_24px_rgba(212,234,220,0.35),0_0_0_52px_rgba(212,234,220,0.18)]" />
        <p className="relative text-[11px] font-bold uppercase tracking-[0.14em] text-[#13845d]">
          Session Insights
        </p>
        <h1 className="relative mt-1.5 text-2xl font-extrabold text-[#18352a] sm:text-3xl">
          Detection Analytics
        </h1>
        <p className="relative mt-2 max-w-2xl text-sm leading-relaxed text-[#5c7166]">
          Explore waste category distribution, detection confidence, and inference latency
          from real predictions made during this session.
        </p>
      </section>

      {/* Metrics */}
      <section className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <div className="text-xs font-semibold text-[#64736b]">Total objects</div>
          <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
            {total}
          </div>
          <div className="mt-1 text-xs text-[#8a9992]">
            Across {history.length} analyzed image{history.length === 1 ? "" : "s"}
          </div>
        </div>

        <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <div className="text-xs font-semibold text-[#64736b]">Average confidence</div>
          <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
            {total > 0 ? `${(averageConfidence * 100).toFixed(1)}%` : "—"}
          </div>
          <div className="mt-1 text-xs text-[#8a9992]">Filtered detections mean</div>
        </div>

        <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <div className="text-xs font-semibold text-[#64736b]">Avg inference speed</div>
          <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
            {history.length > 0 ? `${avgInferenceMs.toFixed(0)} ms` : "—"}
          </div>
          <div className="mt-1 text-xs text-[#8a9992]">Backend processing latency</div>
        </div>
      </section>

      <div className="grid gap-5 lg:grid-cols-2">
        {/* Bar Breakdown */}
        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h2 className="text-sm font-bold text-[#18352a]">Objects by class</h2>
          {total === 0 ? (
            <div className="mt-4 rounded-xl border border-[#e5ece7] bg-[#f8fbf9] p-5 text-sm text-[#64736b]">
              Run detection on an image to populate class counts.
            </div>
          ) : (
            <div className="mt-5 space-y-3.5">
              {WASTE_CLASSES.map((cls) => {
                const count = counts[cls] ?? 0;
                const meta = getClassMeta(cls);
                const widthPct = (count / maxCount) * 100;
                const sharePct = total > 0 ? (count / total) * 100 : 0;
                return (
                  <div key={cls}>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-[#18352a]">{meta.label}</span>
                      <span className="font-mono text-[#64736b]">
                        {count} ({sharePct.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="mt-1.5 h-3 w-full overflow-hidden rounded-full bg-[#eef4f0]">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${widthPct}%`, backgroundColor: meta.color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* SVG Donut Chart */}
        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h2 className="text-sm font-bold text-[#18352a]">Category distribution</h2>
          {total === 0 ? (
            <div className="mt-4 rounded-xl border border-[#e5ece7] bg-[#f8fbf9] p-5 text-sm text-[#64736b]">
              Run detection on an image to see category proportions.
            </div>
          ) : (
            <div className="mt-4 flex flex-col items-center gap-6 sm:flex-row sm:justify-around">
              <div className="relative flex h-48 w-48 items-center justify-center">
                <svg viewBox="0 0 180 180" className="h-full w-full -rotate-90">
                  <circle
                    cx="90"
                    cy="90"
                    r={radius}
                    fill="none"
                    stroke="#eef4f0"
                    strokeWidth="22"
                  />
                  {segments.map((seg) => (
                    <circle
                      key={seg.cls}
                      cx="90"
                      cy="90"
                      r={radius}
                      fill="none"
                      stroke={seg.color}
                      strokeWidth="22"
                      strokeDasharray={`${seg.dash} ${circumference - seg.dash}`}
                      strokeDashoffset={seg.offset}
                    />
                  ))}
                </svg>
                <div className="absolute text-center">
                  <div className="font-display text-2xl font-extrabold text-[#18352a]">
                    {total}
                  </div>
                  <div className="text-[11px] font-medium text-[#64736b]">items</div>
                </div>
              </div>

              <ul className="space-y-2 text-xs">
                {segments.map((seg) => (
                  <li key={seg.cls} className="flex items-center gap-2.5">
                    <span
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ backgroundColor: seg.color }}
                    />
                    <span className="font-medium text-[#18352a]">{seg.label}</span>
                    <span className="font-mono text-[#64736b]">
                      {Math.round((seg.count / total) * 100)}%
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
