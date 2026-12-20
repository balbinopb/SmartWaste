"use client";

import { ArrowUpRight, ChevronDown, RotateCcw, Trash2 } from "lucide-react";
import { getApiBaseUrl } from "@/lib/api";
import {
  getClassMeta,
  summarizeDetections,
  WASTE_CLASSES,
  type HistoryEntry,
} from "@/lib/types";
import { SmartWasteLogo } from "./SmartWasteLogo";

interface ResearchSectionsProps {
  history: HistoryEntry[];
  isPreviewModel: boolean;
  canUndoClear: boolean;
  onClearHistory: () => void;
  onUndoClearHistory: () => void;
}

const TAXONOMY_DETAILS: Record<string, { mapped: string; recycling: string }> = {
  plastic_bottle: {
    mapped: "Clear plastic bottle, other plastic bottle, bottle cap",
    recycling: "PET / HDPE high-value rigid recyclable",
  },
  plastic_bag_wrapper: {
    mapped: "Plastic film, crisp packet, single-use carrier & garbage bags",
    recycling: "Flexible film — requires dry separate collection",
  },
  can: {
    mapped: "Drink can, food tin can, aerosol, metal pop tab",
    recycling: "Aluminum / steel — infinitely recyclable metal",
  },
  paper_carton: {
    mapped: "Normal paper, paper bag, drink carton, corrugated & meal cartons",
    recycling: "Cellulose fiber — sort dry away from food grease",
  },
  glass: {
    mapped: "Glass bottle, broken glass shards, glass jar",
    recycling: "High safety priority for campus cleaning teams",
  },
  plastic_cup_container: {
    mapped: "Disposable cup, plastic lid, takeaway container, spread tub",
    recycling: "PP / PS food-grade single-use packaging",
  },
};

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Input & EXIF Guard",
    body: "Client validates MIME type and downscales uploads to ≤1280px. FastAPI verifies image magic bytes via Pillow, auto-rotates mobile EXIF orientation, and enforces a 10 MB limit.",
  },
  {
    step: "02",
    title: "One-Stage YOLO11s",
    body: "Anchor-free 800×800 letterboxed forward pass with C2PSA spatial attention on Hugging Face Spaces, prioritizing sharp small-litter recall alongside fast cloud latency.",
  },
  {
    step: "03",
    title: "Class-Agnostic NMS (IoU 0.45)",
    body: "Candidate boxes above a low 0.05 floor are deduplicated across classes to prevent overlapping glass/plastic duplicates and returned as compact JSON coordinates.",
  },
  {
    step: "04",
    title: "Client <canvas> & Audit Export",
    body: "Browser renders bounding boxes natively on HTML5 <canvas>, enabling 0 ms confidence-slider scrubbing, class isolation, and one-click PNG, CSV, and JSON inspection reports.",
  },
];

const BENCHMARK_HIGHLIGHTS = [
  {
    label: "Held-out TACO mAP@50",
    value: "39.2%",
    sub: "+8.1% vs YOLOv8n · 30.7% mAP@50–95",
  },
  {
    label: "Multi-source mAP@50",
    value: "48.2%",
    sub: "+29.0% vs 19.2% baseline · 973 val imgs",
  },
  {
    label: "Precision / Recall",
    value: "51.3% / 38.3%",
    sub: "43.9% F1 on 0%-leakage TACO val",
  },
  {
    label: "Live cloud latency",
    value: "~60 ms",
    sub: "800×800 on HF Spaces · 18.3 MB ckpt",
  },
];

const MODEL_ABLATION = [
  {
    model: "YOLOv8n @ 640px (Baseline)",
    params: "3.14M",
    tacoVal: "31.1% / 23.6%",
    multiVal: "19.2% / 14.3%",
    f1: "34.7%",
    active: false,
  },
  {
    model: "YOLO11s @ 800px — Stage 1 (Multi-Dataset)",
    params: "9.43M",
    tacoVal: "37.2% / 28.1%",
    multiVal: "52.5% / 35.0%",
    f1: "37.6%",
    active: false,
  },
  {
    model: "YOLO11s @ 800px — Stage 2 (Deployed)",
    params: "9.43M",
    tacoVal: "39.2% / 30.7%",
    multiVal: "48.2% / 33.3%",
    f1: "43.9%",
    active: true,
  },
];

const PER_CLASS_RESULTS = [
  { cls: "plastic_bottle", tacoVal: "65.7%", tacoTest: "43.6%", multiVal: "73.4%" },
  { cls: "can", tacoVal: "63.0%", tacoTest: "53.8%", multiVal: "46.9%" },
  { cls: "glass", tacoVal: "17.0%", tacoTest: "15.0%", multiVal: "60.7%" },
  { cls: "plastic_bag_wrapper", tacoVal: "33.8%", tacoTest: "29.0%", multiVal: "43.3%" },
  { cls: "paper_carton", tacoVal: "31.7%", tacoTest: "35.7%", multiVal: "41.7%" },
  { cls: "plastic_cup_container", tacoVal: "23.9%", tacoTest: "26.9%", multiVal: "23.4%" },
];

export function ResearchSections({
  history,
  isPreviewModel,
  canUndoClear,
  onClearHistory,
  onUndoClearHistory,
}: ResearchSectionsProps) {
  const allDetections = history.flatMap((h) => h.detections);
  const { counts, averageConfidence, activeCategories } =
    summarizeDetections(allDetections);
  const total = allDetections.length;
  const chartClasses = Object.entries(counts)
    .filter(([, count]) => count > 0)
    .sort((a, b) => b[1] - a[1]);
  const maxCount = Math.max(1, ...chartClasses.map(([, c]) => c));
  const avgLatency =
    history.length > 0
      ? history.reduce((sum, h) => sum + h.inferenceMs, 0) / history.length
      : 0;

  const nonZeroClasses = chartClasses.map(([cls, count]) => ({
    cls,
    count,
    meta: getClassMeta(cls),
  }));

  const radius = 64;
  const circumference = 2 * Math.PI * radius;
  const segments = nonZeroClasses.reduce<
    { cls: string; count: number; color: string; label: string; dash: number; offset: number }[]
  >((acc, item) => {
    const used = acc.reduce((sum, s) => sum + s.dash, 0);
    const dash = total > 0 ? (item.count / total) * circumference : 0;
    acc.push({
      cls: item.cls,
      count: item.count,
      color: item.meta.lightColor,
      label: item.meta.label,
      dash,
      offset: -used,
    });
    return acc;
  }, []);

  return (
    <div className="space-y-32 sm:space-y-40">
      {/* 1. Session Analytics & Telemetry */}
      <section id="analytics" className="scroll-reveal">
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-ds-hairline pb-6">
          <div>
            <p className="font-mono-label text-xs uppercase text-ds-body-muted">
              01 / Live Session Telemetry
            </p>
            <h2 className="mt-2 font-display text-3xl font-normal text-ds-cohere-black sm:text-5xl">
              Inspection analytics
            </h2>
          </div>

          <div className="flex items-center gap-3">
            <div role="status" aria-live="polite">
              {canUndoClear && history.length === 0 && (
                <div className="inline-flex items-center gap-2.5 rounded-ds-pill border border-ds-hairline bg-ds-soft-stone px-3.5 py-1.5 text-xs text-ds-ink">
                  <span>Session log cleared.</span>
                  <button
                    type="button"
                    onClick={onUndoClearHistory}
                    className="inline-flex items-center gap-1 font-medium text-ds-action-blue underline underline-offset-2 hover:opacity-80"
                  >
                    <RotateCcw
                      className="h-3.5 w-3.5 shrink-0"
                      strokeWidth={2}
                      absoluteStrokeWidth
                      aria-hidden="true"
                    />
                    Undo
                  </button>
                </div>
              )}
            </div>

            {history.length > 0 && (
              <button
                type="button"
                onClick={onClearHistory}
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-ds-error ps-3.5 pe-4 py-2 text-xs font-medium text-ds-error transition-[scale,color,background-color,border-color] duration-150 ease-out hover:bg-ds-error/5 enabled:active:scale-[0.96]"
              >
                <Trash2
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={2}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                Clear session log
              </button>
            )}
          </div>
        </div>

        {/* Unframed Rule-Separated Stat Strip */}
        <div className="grid grid-cols-2 gap-x-6 border-b border-ds-hairline sm:grid-cols-4 sm:gap-x-0">
          {[
            { label: "Total objects", value: String(total), sub: "Filtered detections" },
            {
              label: "Categories active",
              value: isPreviewModel ? String(activeCategories) : `${activeCategories} / 6`,
              sub: isPreviewModel ? "Detected in COCO preview" : "Of 6 TACO waste classes",
            },
            {
              label: "Images analyzed",
              value: String(history.length),
              sub: "Saved in browser",
            },
            {
              label: "Avg confidence / speed",
              value:
                total > 0
                  ? `${Math.round(averageConfidence * 100)}%`
                  : history.length > 0
                    ? `${avgLatency.toFixed(0)} ms`
                    : "—",
              sub:
                history.length > 0
                  ? `${avgLatency.toFixed(0)} ms mean latency`
                  : "Run a scan above",
            },
          ].map((stat, idx) => (
            <div
              key={stat.label}
              className={`py-6 ${idx > 0 ? "sm:border-s sm:border-ds-hairline sm:ps-6" : ""} ${idx < 3 ? "sm:pe-4" : ""}`}
            >
              <div className="font-mono-label text-xs uppercase text-ds-body-muted">
                {stat.label}
              </div>
              <div className="mt-2 font-display text-3xl font-normal tabular-nums text-ds-cohere-black sm:text-4xl">
                {stat.value}
              </div>
              <div className="mt-1 text-xs text-ds-body-muted">{stat.sub}</div>
            </div>
          ))}
        </div>

        {/* Charts + Recent Scans */}
        <div className="scroll-reveal mt-10 grid gap-12 lg:grid-cols-3">
          {/* Bar Breakdown */}
          <div>
            <h3 className="text-base font-medium text-ds-cohere-black">
              Distribution by class
            </h3>
            {total === 0 ? (
              <p className="mt-3 text-sm text-ds-body-muted">
                No detections recorded yet. Run an image in the playground above to populate
                live session charts.
              </p>
            ) : (
              <div className="mt-4 space-y-3">
                {nonZeroClasses.map(({ cls, count, meta }) => {
                  const pct = (count / maxCount) * 100;
                  return (
                    <div key={cls}>
                      <div className="flex justify-between text-xs">
                        <span className="text-ds-ink">{meta.label}</span>
                        <span className="font-mono tabular-nums text-ds-body-muted">
                          {count}
                        </span>
                      </div>
                      <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-ds-soft-stone">
                        <div
                          className="h-full w-full origin-left rtl:origin-right rounded-full motion-safe:transition-transform motion-safe:duration-300 motion-safe:ease-out"
                          style={{
                            transform: `scaleX(${pct / 100})`,
                            backgroundColor: meta.lightColor,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Donut Breakdown */}
          <div className="@container">
            <h3 className="text-base font-medium text-ds-cohere-black">
              Material share
            </h3>
            {total === 0 ? (
              <p className="mt-3 text-sm text-ds-body-muted">
                Proportional breakdown across detected waste categories appears here after
                your first scan.
              </p>
            ) : (
              <div className="mt-4 flex flex-col items-start gap-5 @min-[340px]:flex-row @min-[340px]:items-center">
                <div className="relative flex h-40 w-40 shrink-0 items-center justify-center">
                  <svg viewBox="0 0 160 160" className="h-full w-full -rotate-90" aria-hidden="true">
                    <circle
                      cx="80"
                      cy="80"
                      r={radius}
                      fill="none"
                      className="stroke-ds-soft-stone"
                      strokeWidth="18"
                    />
                    {segments.map((seg) => (
                      <circle
                        key={seg.cls}
                        cx="80"
                        cy="80"
                        r={radius}
                        fill="none"
                        stroke={seg.color}
                        strokeWidth="18"
                        strokeDasharray={`${seg.dash} ${circumference - seg.dash}`}
                        strokeDashoffset={seg.offset}
                      />
                    ))}
                  </svg>
                  <div className="absolute text-center">
                    <div className="font-display text-2xl tabular-nums text-ds-cohere-black">
                      {total}
                    </div>
                    <div className="font-mono-label text-xs uppercase text-ds-body-muted">
                      items
                    </div>
                  </div>
                </div>
                <ul className="min-w-0 flex-1 space-y-1.5 text-xs">
                  {segments.map((seg) => (
                    <li key={seg.cls} className="flex items-center gap-2">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: seg.color }}
                        aria-hidden="true"
                      />
                      <span className="min-w-0 text-ds-ink">{seg.label}</span>
                      <span className="shrink-0 font-mono tabular-nums text-ds-body-muted">
                        {Math.round((seg.count / total) * 100)}%
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Recent Inspection Log */}
          <div>
            <h3 className="text-base font-medium text-ds-cohere-black">
              Recent audit log
            </h3>
            {history.length === 0 ? (
              <p className="mt-3 text-sm text-ds-body-muted">
                Scanned filenames, detection counts, and inference timings are logged locally
                for quick reporting.
              </p>
            ) : (
              <div className="mt-4 divide-y divide-ds-hairline border-t border-b border-ds-hairline text-xs">
                {history.slice(0, 5).map((item) => (
                  <div
                    key={item.id}
                    className="flex items-start justify-between gap-3 py-2.5"
                  >
                    <span className="min-w-0 break-words font-medium text-ds-ink">
                      {item.filename}
                    </span>
                    <span className="shrink-0 font-mono tabular-nums text-ds-body-muted">
                      {item.detections.length} obj · {item.inferenceMs.toFixed(0)}ms
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 2. Waste Taxonomy (Soft Stone Mineral Cards) */}
      <section id="taxonomy">
        <div className="scroll-reveal max-w-2xl">
          <p className="font-mono-label text-xs uppercase text-ds-body-muted">
            02 / Dataset Taxonomy
          </p>
          <h2 className="mt-2 font-display text-3xl font-normal text-ds-cohere-black sm:text-5xl">
            60 TACO categories, distilled into 6 actionable classes.
          </h2>
          <p className="mt-4 text-base leading-relaxed text-ds-body-muted">
            We consolidate public TACO litter annotations into six practical waste streams
            aligned with real campus sorting workflows.
          </p>
        </div>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {WASTE_CLASSES.map((cls, index) => {
            const meta = getClassMeta(cls);
            const info = TAXONOMY_DETAILS[cls];
            return (
              <article
                key={cls}
                className="scroll-reveal flex flex-col justify-between rounded-ds-sm bg-ds-soft-stone p-8"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs text-ds-body-muted">
                      CLASS 0{index}
                    </span>
                    <span
                      className="h-3 w-3 shrink-0 rounded-full"
                      style={{ backgroundColor: meta.lightColor }}
                      aria-hidden="true"
                    />
                  </div>
                  <h3 className="mt-4 font-display text-2xl font-normal text-ds-cohere-black">
                    {meta.label}
                  </h3>
                  <p className="mt-3 text-sm leading-relaxed text-ds-ink">
                    {info?.mapped}
                  </p>
                </div>
                <div className="mt-6 border-t border-ds-hairline pt-3 text-xs text-ds-body-muted">
                  {info?.recycling}
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* 3. Method & System Architecture (Signature Deep Green Band) */}
      <section
        id="architecture"
        className="scroll-reveal relative overflow-hidden rounded-ds-lg bg-ds-deep-green px-6 py-16 text-ds-on-dark sm:px-12 sm:py-24"
      >
        <SmartWasteLogo
          tone="green"
          className="scroll-watermark pointer-events-none absolute -end-16 -top-16 h-96 w-96 opacity-[0.09]"
        />
        <div className="relative max-w-3xl">
          <p className="inline-flex items-center gap-2 font-mono-label text-xs uppercase text-ds-pale-green">
            <SmartWasteLogo tone="green" className="h-5 w-5 shrink-0" />
            03 / Method &amp; System Architecture
          </p>
          <h2 className="mt-3 font-display text-3xl font-normal leading-tight text-white sm:text-5xl">
            One-stage detection engineered for zero-cost cloud deployment.
          </h2>
          <p className="mt-4 text-base leading-relaxed text-white/80">
            SmartWaste pairs a decoupled Next.js client on Vercel with a fine-tuned YOLO11s
            FastAPI service on Hugging Face Spaces — keeping inference fast while offloading
            rendering and threshold exploration to the browser.
          </p>
        </div>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {PIPELINE_STEPS.map((item) => (
            <div
              key={item.step}
              className="scroll-reveal rounded-ds-sm border border-white/15 bg-white/[0.04] p-6"
            >
              <span className="font-mono text-xs text-ds-pale-green">
                STAGE {item.step}
              </span>
              <h3 className="mt-3 font-display text-xl font-normal text-white">
                {item.title}
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-white/80">{item.body}</p>
            </div>
          ))}
        </div>

        <details className="group mt-10 border-t border-white/15 pt-6">
          <summary className="inline-flex cursor-pointer list-none items-center gap-2 font-mono-label text-xs uppercase text-ds-pale-green transition-opacity duration-150 ease-out hover:opacity-80">
            Security, privacy &amp; checkpoint portability
            <ChevronDown
              className="h-4 w-4 shrink-0 motion-safe:transition-transform motion-safe:duration-200 motion-safe:ease-out group-open:rotate-180"
              strokeWidth={2}
              absoluteStrokeWidth
              aria-hidden="true"
            />
          </summary>

          <div className="mt-6 grid gap-6 text-xs text-white/80 sm:grid-cols-3">
            <div>
              <span className="font-mono-label uppercase text-ds-pale-green">
                Abuse &amp; Input Guards
              </span>
              <p className="mt-1.5">
                10 MB payload ceiling, Pillow magic-byte validation, concurrency Semaphore(2),
                and sliding-window 30 req/min per-IP rate limiting.
              </p>
            </div>
            <div>
              <span className="font-mono-label uppercase text-ds-pale-green">
                Privacy by Design
              </span>
              <p className="mt-1.5">
                Uploaded photos are decoded in RAM via BytesIO and discarded immediately after
                inference; scan history stays strictly in your browser.
              </p>
            </div>
            <div>
              <span className="font-mono-label uppercase text-ds-pale-green">
                Checkpoint Portability
              </span>
              <p className="mt-1.5">
                Backend auto-detects <code className="font-mono text-white">best.onnx</code>{" "}
                (ONNX Runtime CPU) with seamless fallback to Ultralytics{" "}
                <code className="font-mono text-white">best.pt</code>.
              </p>
            </div>
          </div>
        </details>
      </section>

      {/* 4. Research Specifications, Benchmarks & Team (Cohere Research-Table Pattern) */}
      <section id="specs" className="scroll-reveal">
        <div className="max-w-2xl">
          <p className="font-mono-label text-xs uppercase text-ds-body-muted">
            04 / Benchmarks, Specifications &amp; Attribution
          </p>
          <h2 className="mt-2 font-display text-3xl font-normal text-ds-cohere-black sm:text-5xl">
            Model card &amp; evaluation results
          </h2>
          <p className="mt-4 text-base leading-relaxed text-ds-body-muted">
            Two-stage fine-tuned YOLO11s evaluated on strictly held-out TACO and multi-source
            validation splits with zero train-test image leakage.
          </p>
        </div>

        {/* Unframed Rule-Separated Benchmark KPI Strip */}
        <div className="mt-10 grid grid-cols-2 gap-x-6 border-t border-b border-ds-hairline sm:grid-cols-4 sm:gap-x-0">
          {BENCHMARK_HIGHLIGHTS.map((stat, idx) => (
            <div
              key={stat.label}
              className={`py-6 ${idx > 0 ? "sm:border-s sm:border-ds-hairline sm:ps-6" : ""} ${idx < 3 ? "sm:pe-4" : ""}`}
            >
              <div className="font-mono-label text-xs uppercase text-ds-body-muted">
                {stat.label}
              </div>
              <div className="mt-2 font-display text-3xl font-normal tabular-nums text-ds-cohere-black sm:text-4xl">
                {stat.value}
              </div>
              <div className="mt-1 text-xs text-ds-body-muted">{stat.sub}</div>
            </div>
          ))}
        </div>

        {/* Collapsible Ablation & Per-Class Breakdown (keeps page uncluttered) */}
        <details className="group border-b border-ds-hairline py-5">
          <summary className="inline-flex cursor-pointer list-none items-center gap-2 font-mono-label text-xs uppercase text-ds-deep-green transition-opacity duration-150 ease-out hover:opacity-80">
            View YOLOv8n → YOLO11s ablation &amp; per-class AP@50 breakdown
            <ChevronDown
              className="h-4 w-4 shrink-0 motion-safe:transition-transform motion-safe:duration-200 motion-safe:ease-out group-open:rotate-180"
              strokeWidth={2}
              absoluteStrokeWidth
              aria-hidden="true"
            />
          </summary>

          <div className="mt-6 grid gap-10 lg:grid-cols-2">
            {/* Baseline vs Upgraded Model Ablation */}
            <div className="min-w-0">
              <h3 className="text-sm font-medium text-ds-cohere-black">
                Model progression (standard COCO mAP@50 / mAP@50–95)
              </h3>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full min-w-[440px] border-collapse text-start text-xs">
                  <thead>
                    <tr className="border-b border-ds-hairline font-mono-label uppercase text-ds-body-muted">
                      <th className="py-2 pe-3 font-normal text-start">Configuration</th>
                      <th className="py-2 px-2 font-normal text-end">TACO Val</th>
                      <th className="py-2 px-2 font-normal text-end">Multi Val</th>
                      <th className="py-2 ps-2 font-normal text-end">TACO F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-ds-hairline">
                    {MODEL_ABLATION.map((row) => (
                      <tr
                        key={row.model}
                        className={row.active ? "bg-ds-soft-stone/70 font-medium text-ds-cohere-black" : "text-ds-ink"}
                      >
                        <td className="py-2.5 pe-3">
                          <span>{row.model}</span>
                          <span className="ms-1.5 font-mono text-[11px] text-ds-body-muted">
                            ({row.params})
                          </span>
                        </td>
                        <td className="py-2.5 px-2 text-end font-mono tabular-nums">{row.tacoVal}</td>
                        <td className="py-2.5 px-2 text-end font-mono tabular-nums">{row.multiVal}</td>
                        <td className="py-2.5 ps-2 text-end font-mono tabular-nums">{row.f1}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-2.5 text-xs leading-relaxed text-ds-body-muted">
                Held-out TACO test split (134 images, 0% overlap): <strong className="font-medium text-ds-ink">34.0% mAP@50</strong> / 25.3% mAP@50–95 (39.5% F1).
              </p>
            </div>

            {/* Per-Class AP@50 Breakdown */}
            <div className="min-w-0">
              <h3 className="text-sm font-medium text-ds-cohere-black">
                Per-class AP@50 (deployed YOLO11s Stage 2)
              </h3>
              <div className="mt-3 overflow-x-auto">
                <table className="w-full min-w-[380px] border-collapse text-start text-xs">
                  <thead>
                    <tr className="border-b border-ds-hairline font-mono-label uppercase text-ds-body-muted">
                      <th className="py-2 pe-3 font-normal text-start">Waste Class</th>
                      <th className="py-2 px-2 font-normal text-end">TACO Val</th>
                      <th className="py-2 px-2 font-normal text-end">TACO Test</th>
                      <th className="py-2 ps-2 font-normal text-end">Multi Val</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-ds-hairline">
                    {PER_CLASS_RESULTS.map((row) => {
                      const meta = getClassMeta(row.cls);
                      return (
                        <tr key={row.cls} className="text-ds-ink">
                          <td className="py-2.5 pe-3">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="h-2 w-2 shrink-0 rounded-full"
                                style={{ backgroundColor: meta.lightColor }}
                                aria-hidden="true"
                              />
                              <span>{meta.label}</span>
                            </span>
                          </td>
                          <td className="py-2.5 px-2 text-end font-mono tabular-nums">{row.tacoVal}</td>
                          <td className="py-2.5 px-2 text-end font-mono tabular-nums">{row.tacoTest}</td>
                          <td className="py-2.5 ps-2 text-end font-mono tabular-nums">{row.multiVal}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="mt-2.5 text-xs leading-relaxed text-ds-body-muted">
                Note: TACO val/test glass instances (16 / 12) are predominantly tiny broken shards, while intact glass bottles score <strong className="font-medium text-ds-ink">60.7% AP@50</strong> on multi-source validation.
              </p>
            </div>
          </div>
        </details>

        <div className="divide-y divide-ds-hairline border-b border-ds-hairline">
          {[
            {
              key: "Base Architecture",
              val: "YOLO11s (anchor-free one-stage detector with C2PSA spatial attention, 800×800 input, 9.43M parameters, 18.28 MB)",
              tag: "DETECTOR",
            },
            {
              key: "Training Dataset",
              val: "5 harmonized open sources — TACO (MIT), Bangladesh Recyclable Waste (CC BY 4.0), RealDirt (CC BY 4.0), dmedhi & keremberke (CC BY 4.0), zero-conflict filtered across 6 classes",
              tag: "DATASET",
            },
            {
              key: "Evaluation Results",
              val: "Held-out TACO Val: 39.2% mAP@50 / 30.7% mAP@50–95 (51.3% P, 38.3% R, 43.9% F1) · Held-out TACO Test: 34.0% mAP@50 · Multi-source Val (973 imgs): 48.2% mAP@50 (+29.0% over YOLOv8n)",
              tag: "BENCHMARK",
            },
            {
              key: "Inference Backend",
              val: getApiBaseUrl(),
              tag: "HF SPACES",
              href: `${getApiBaseUrl()}/docs`,
            },
            {
              key: "Research Team",
              val: "Balbino Pedro Baptista · Maliki Kadafa Tsaqif · Almer Akbar Alqifari — Telkom University",
              tag: "AUTHORS",
            },
            {
              key: "Open-Source Licenses",
              val: "Ultralytics YOLO11, TACO (MIT), Bangladesh Recyclable Waste & RealDirt (CC BY 4.0), Next.js, FastAPI, ONNX Runtime, Gradio",
              tag: "ATTRIBUTION",
            },
          ].map((row) => (
            <div
              key={row.key}
              className="grid items-center gap-3 py-5 sm:grid-cols-[200px_minmax(0,1fr)_auto]"
            >
              <div className="font-medium text-ds-cohere-black">{row.key}</div>
              <div className="min-w-0 text-sm text-ds-body-muted">
                {row.href ? (
                  <a
                    href={row.href}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 break-all text-ds-action-blue underline underline-offset-4 hover:opacity-80"
                  >
                    <span className="font-mono text-xs">{row.val}</span>
                    <ArrowUpRight
                      className="h-3.5 w-3.5 shrink-0"
                      strokeWidth={1.5}
                      absoluteStrokeWidth
                      aria-hidden="true"
                    />
                  </a>
                ) : (
                  row.val
                )}
              </div>
              <span className="w-fit rounded-ds-xs bg-ds-soft-stone px-2 py-0.5 font-mono-label text-xs uppercase text-ds-body-muted">
                {row.tag}
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
