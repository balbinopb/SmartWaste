"use client";

/* eslint-disable @next/next/no-img-element */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  ChevronDown,
  ChevronUp,
  Columns2,
  Download,
  FileJson,
  FileSpreadsheet,
  Image as ImageIcon,
  Loader2,
  ScanSearch,
  Upload,
} from "lucide-react";
import { ApiError, detectWaste } from "@/lib/api";
import {
  downloadCanvasPng,
  downloadDetectionsCsv,
  downloadDetectionsJson,
} from "@/lib/export";
import {
  MAX_UPLOAD_MB,
  prepareImageForDetection,
  type PreparedImage,
} from "@/lib/image";
import {
  getClassMeta,
  SAMPLE_SCENES,
  summarizeDetections,
  WASTE_CLASSES,
  type DetectionItem,
  type DetectResponse,
  type HistoryEntry,
  type SampleScene,
  type ServerState,
} from "@/lib/types";
import { CameraCapture } from "./CameraCapture";
import { DetectionCanvas } from "./DetectionCanvas";
import { SmartWasteLogo } from "./SmartWasteLogo";

interface InteractivePlaygroundProps {
  serverState: ServerState;
  onAddHistory: (entry: HistoryEntry) => void;
}

type ViewMode = "annotated" | "split" | "original";

export function InteractivePlayground({
  serverState,
  onAddHistory,
}: InteractivePlaygroundProps) {
  const [inputMode, setInputMode] = useState<"upload" | "camera">("upload");
  const [viewMode, setViewMode] = useState<ViewMode>("annotated");
  const [activeSampleId, setActiveSampleId] = useState<string | null>(
    SAMPLE_SCENES[0].id
  );
  const [prepared, setPrepared] = useState<PreparedImage | null>(null);
  const [confidence, setConfidence] = useState<number>(0.25);
  const [hiddenClasses, setHiddenClasses] = useState<Set<string>>(() => new Set());
  const [isDragging, setIsDragging] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [highlightedId, setHighlightedId] = useState<number | null>(null);
  const [showAllInstances, setShowAllInstances] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const autoLoadedRef = useRef(false);

  useEffect(() => {
    const url = prepared?.previewUrl;
    return () => {
      if (url && url.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [prepared?.previewUrl]);

  const thresholdDetections: DetectionItem[] = useMemo(() => {
    if (!result) return [];
    return result.detections.filter((d) => d.confidence >= confidence);
  }, [result, confidence]);

  const chipClasses: string[] = useMemo(() => {
    const detectedNames = Array.from(new Set(thresholdDetections.map((d) => d.class_name)));
    if (result?.runtime === "ultralytics-preview") {
      return detectedNames.length > 0 ? detectedNames : ["bottle", "cup", "wine glass"];
    }
    const merged = [...WASTE_CLASSES] as string[];
    for (const name of detectedNames) {
      if (!merged.includes(name)) merged.push(name);
    }
    return merged;
  }, [result, thresholdDetections]);

  const visibleDetections: DetectionItem[] = useMemo(() => {
    return thresholdDetections.filter((d) => !hiddenClasses.has(d.class_name));
  }, [thresholdDetections, hiddenClasses]);

  const thresholdSummary = useMemo(
    () => summarizeDetections(thresholdDetections),
    [thresholdDetections]
  );

  const visibleSummary = useMemo(
    () => summarizeDetections(visibleDetections),
    [visibleDetections]
  );

  const toggleClassFilter = (cls: string) => {
    setHiddenClasses((prev) => {
      const next = new Set(prev);
      if (next.has(cls)) next.delete(cls);
      else next.add(cls);
      return next;
    });
  };

  const runDetectionOnBlob = useCallback(
    async (
      blob: Blob,
      filename: string,
      source: "upload" | "camera" | "sample",
      previewUrlOverride?: string,
      recordHistory = true
    ) => {
      setErrorMsg(null);
      setIsRunning(true);
      setHighlightedId(null);
      setShowAllInstances(false);

      try {
        const response = await detectWaste(blob, filename, { confMin: 0.05, iou: 0.45 });
        if (previewUrlOverride) {
          setPrepared({
            blob,
            previewUrl: previewUrlOverride,
            filename,
            width: response.image.width,
            height: response.image.height,
          });
        }
        setResult(response);
        setHiddenClasses(new Set());

        if (recordHistory) {
          const active = response.detections.filter((d) => d.confidence >= confidence);
          onAddHistory({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            filename,
            source,
            timestamp: new Date().toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            }),
            inferenceMs: response.inference_ms,
            thresholdUsed: confidence,
            detections: active,
          });
        }
      } catch (err) {
        if (err instanceof ApiError) {
          setErrorMsg(err.message);
        } else {
          setErrorMsg(
            "Unable to reach the AI backend. If your Hugging Face Space is waking up, wait a few seconds and retry."
          );
        }
        throw err;
      } finally {
        setIsRunning(false);
      }
    },
    [confidence, onAddHistory]
  );

  const selectSampleScene = useCallback(
    async (scene: SampleScene, recordHistory = true) => {
      setInputMode("upload");
      setActiveSampleId(scene.id);
      setErrorMsg(null);
      setHighlightedId(null);

      try {
        const res = await fetch(scene.path);
        const blob = await res.blob();
        setPrepared({
          blob,
          previewUrl: scene.path,
          filename: scene.filename,
          width: 1200,
          height: 896,
        });
        if (serverState.kind === "ready") {
          await runDetectionOnBlob(blob, scene.filename, "sample", scene.path, recordHistory);
        }
      } catch {
        // Error surfaced via errorMsg
      }
    },
    [runDetectionOnBlob, serverState.kind]
  );

  useEffect(() => {
    if (serverState.kind === "ready" && !autoLoadedRef.current) {
      autoLoadedRef.current = true;
      void selectSampleScene(SAMPLE_SCENES[0], false);
    }
  }, [serverState.kind, selectSampleScene]);

  const handleFile = async (file: File) => {
    setActiveSampleId(null);
    setErrorMsg(null);
    setResult(null);
    setHighlightedId(null);
    try {
      const next = await prepareImageForDetection(file);
      setPrepared(next);
      if (serverState.kind === "ready") {
        await runDetectionOnBlob(next.blob, next.filename, "upload");
      }
    } catch (err) {
      if (!(err instanceof ApiError)) {
        setErrorMsg(err instanceof Error ? err.message : "Could not read image.");
      }
    }
  };

  const handleRunClick = async () => {
    if (!prepared) return;
    try {
      await runDetectionOnBlob(
        prepared.blob,
        prepared.filename,
        activeSampleId ? "sample" : "upload"
      );
    } catch {
      // Displayed via errorMsg
    }
  };

  const handleCameraFrame = useCallback(
    async (blob: Blob, filename: string, previewUrl: string) => {
      setActiveSampleId(null);
      await runDetectionOnBlob(blob, filename, "camera", previewUrl, true);
    },
    [runDetectionOnBlob]
  );

  const canRunInference = serverState.kind === "ready";
  const isPreviewModel =
    serverState.kind === "ready" && serverState.health.runtime === "ultralytics-preview";

  const statusAnnouncement = isRunning
    ? "Running YOLOv8n inference"
    : result
      ? `${visibleDetections.length} objects detected at ${Math.round(confidence * 100)}% confidence`
      : "";

  return (
    <section id="playground">
      {/* Persistent polite live region for screen-reader detection updates */}
      <div role="status" aria-live="polite" className="sr-only">
        {statusAnnouncement}
      </div>

      <div className="overflow-hidden rounded-ds-lg bg-ds-primary text-ds-on-dark">
        {/* Top Console Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 px-5 py-4 sm:px-7">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-2 font-mono-label text-xs uppercase text-ds-pale-green">
              <SmartWasteLogo tone="dark" className="h-5 w-5 shrink-0" />
              Live Interactive Playground
            </span>
            <div className="flex flex-wrap items-center gap-1 rounded-ds-md border border-ds-border-control-dark bg-white/5 p-1 sm:inline-flex sm:gap-0 sm:rounded-ds-pill sm:p-0.5">
              <button
                type="button"
                aria-pressed={inputMode === "upload"}
                onClick={() => setInputMode("upload")}
                className={`inline-flex items-center gap-1.5 rounded-ds-pill ps-3 pe-3.5 py-1.5 text-xs font-medium transition-colors duration-150 ease-out ${
                  inputMode === "upload"
                    ? "bg-ds-canvas text-ds-primary"
                    : "text-white/75 hover:text-white"
                }`}
              >
                <Upload
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={2}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                Samples &amp; Upload
              </button>
              <button
                type="button"
                aria-pressed={inputMode === "camera"}
                onClick={() => setInputMode("camera")}
                className={`inline-flex items-center gap-1.5 rounded-ds-pill ps-3 pe-3.5 py-1.5 text-xs font-medium transition-colors duration-150 ease-out ${
                  inputMode === "camera"
                    ? "bg-ds-canvas text-ds-primary"
                    : "text-white/75 hover:text-white"
                }`}
              >
                <Camera
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={2}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                Live Camera
              </button>
            </div>
          </div>

          {/* Live Confidence Slider + View Mode */}
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-3">
              <label
                htmlFor="playground-conf"
                className="font-mono-label text-xs uppercase tabular-nums text-ds-muted"
              >
                Conf ≥ {Math.round(confidence * 100)}%
              </label>
              <input
                id="playground-conf"
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={confidence}
                onChange={(e) => setConfidence(Number(e.target.value))}
                className="w-28 accent-ds-pale-green sm:w-36"
              />
            </div>

            {result && (
              <div
                className="inline-flex rounded-ds-pill border border-ds-border-control-dark bg-white/5 p-0.5 text-xs"
                role="group"
                aria-label="Canvas view mode"
              >
                {(
                  [
                    { id: "annotated", label: "Annotated", icon: ScanSearch },
                    { id: "split", label: "Split", icon: Columns2 },
                    { id: "original", label: "Original", icon: ImageIcon },
                  ] as const
                ).map(({ id, label, icon: Icon }) => (
                  <button
                    key={id}
                    type="button"
                    aria-label={label}
                    aria-pressed={viewMode === id}
                    onClick={() => setViewMode(id)}
                    className={`inline-flex items-center gap-1.5 rounded-ds-pill px-2.5 py-1.5 transition-colors duration-150 ease-out ${
                      viewMode === id
                        ? "bg-white/15 text-white"
                        : "text-white/75 hover:text-white"
                    }`}
                  >
                    <Icon
                      className="h-3.5 w-3.5 shrink-0"
                      strokeWidth={1.75}
                      absoluteStrokeWidth
                      aria-hidden="true"
                    />
                    <span className="hidden sm:inline">{label}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* 1-Click Sample Waste Gallery Strip */}
        {inputMode === "upload" && (
          <div className="border-b border-white/10 bg-black/30 px-5 py-4 sm:px-7">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono-label text-xs uppercase text-ds-muted">
                Select a waste scene to test immediately, or upload an image
              </span>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-ds-border-control-dark bg-white/10 ps-3 pe-3.5 py-1.5 text-xs font-medium text-white transition-[scale,color,background-color,border-color] duration-150 ease-out hover:bg-white/20 enabled:active:scale-[0.96]"
              >
                <Upload
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={2}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                Upload image
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 min-[420px]:grid-cols-2 sm:grid-cols-4">
              {SAMPLE_SCENES.map((scene) => {
                const selected = activeSampleId === scene.id;
                return (
                  <button
                    key={scene.id}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => void selectSampleScene(scene, true)}
                    className={`group relative overflow-hidden rounded-ds-sm border text-start transition-[border-color,opacity] duration-150 ease-out ${
                      selected
                        ? "border-ds-pale-green ring-1 ring-ds-pale-green"
                        : "border-ds-border-control-dark opacity-90 hover:border-white/60 hover:opacity-100"
                    }`}
                  >
                    <div className="aspect-[16/10] w-full overflow-hidden bg-black">
                      <img
                        src={scene.path}
                        alt={scene.title}
                        className="h-full w-full object-cover outline outline-1 -outline-offset-1 outline-white/10"
                      />
                    </div>
                    <div className="bg-ds-primary/95 px-2.5 py-2">
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="text-xs font-medium leading-snug text-white">
                          {scene.title}
                        </span>
                        {selected && (
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full bg-ds-pale-green"
                            aria-hidden="true"
                          />
                        )}
                      </div>
                      <p className="mt-0.5 text-xs leading-snug text-ds-muted">
                        {scene.subtitle}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Interactive Class Filter Bar + Exports */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-black/15 px-5 py-3 sm:px-7">
          <div className="flex flex-wrap items-center gap-3">
            <span className="me-1 font-mono-label text-xs uppercase text-ds-muted">
              Classes:
            </span>
            {chipClasses.map((cls) => {
              const meta = getClassMeta(cls);
              const enabled = !hiddenClasses.has(cls);
              const count = thresholdSummary.counts[cls] ?? 0;
              return (
                <button
                  key={cls}
                  type="button"
                  aria-pressed={enabled}
                  onClick={() => toggleClassFilter(cls)}
                  className={`inline-flex items-center gap-1.5 rounded-ds-xl border px-3 py-1.5 text-xs transition-colors duration-150 ease-out ${
                    enabled
                      ? "border-ds-border-control-dark bg-white/10 text-white"
                      : "border-ds-border-control-dark bg-transparent text-ds-muted line-through"
                  }`}
                >
                  <span
                    className="h-2 w-2 shrink-0 rounded-full"
                    style={{ backgroundColor: meta.color, opacity: enabled ? 1 : 0.45 }}
                    aria-hidden="true"
                  />
                  <span>{meta.label}</span>
                  {result && (
                    <span className="font-mono text-xs tabular-nums text-white/80">
                      {count}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {result && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => downloadCanvasPng(canvasRef.current, "smartwaste_annotated")}
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-ds-border-control-dark ps-2.5 pe-3 py-1.5 text-xs text-white transition-[scale,color,background-color,border-color] duration-150 ease-out hover:bg-white/10 enabled:active:scale-[0.96]"
              >
                <Download
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={1.75}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                PNG
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadDetectionsCsv(visibleDetections, {
                    filename: prepared?.filename ?? "scan.jpg",
                    threshold: confidence,
                    inferenceMs: result.inference_ms,
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-ds-border-control-dark ps-2.5 pe-3 py-1.5 text-xs text-white transition-[scale,color,background-color,border-color] duration-150 ease-out hover:bg-white/10 enabled:active:scale-[0.96]"
              >
                <FileSpreadsheet
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={1.75}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                CSV
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadDetectionsJson(visibleDetections, {
                    filename: prepared?.filename ?? "scan.jpg",
                    threshold: confidence,
                    inferenceMs: result.inference_ms,
                    model: result.model,
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-ds-border-control-dark ps-2.5 pe-3 py-1.5 text-xs text-white transition-[scale,color,background-color,border-color] duration-150 ease-out hover:bg-white/10 enabled:active:scale-[0.96]"
              >
                <FileJson
                  className="h-3.5 w-3.5 shrink-0"
                  strokeWidth={1.75}
                  absoluteStrokeWidth
                  aria-hidden="true"
                />
                JSON
              </button>
            </div>
          )}
        </div>

        {/* Main Interactive Stage Grid */}
        <div className="grid grid-cols-[minmax(0,1fr)] lg:grid-cols-[minmax(0,1.6fr)_minmax(0,0.9fr)]">
          {/* Left: Visual Canvas / Dropzone / Camera */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void handleFile(file);
            }}
            className={`relative border-b border-white/10 p-5 sm:p-7 lg:border-b-0 lg:border-e transition-colors duration-150 ease-out ${
              isDragging ? "bg-ds-deep-green/35" : ""
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleFile(file);
                e.target.value = "";
              }}
            />

            {inputMode === "camera" ? (
              <div className="space-y-4">
                <CameraCapture
                  disabled={!canRunInference}
                  onCaptureFrame={handleCameraFrame}
                />
                {prepared && result && (
                  <div className="pt-2">
                    <div className="mb-2 flex items-center justify-between text-xs text-ds-muted">
                      <span className="font-mono-label uppercase">Latest Frame Result</span>
                      <span className="font-mono tabular-nums text-ds-pale-green">
                        {result.inference_ms.toFixed(1)} ms
                      </span>
                    </div>
                    <DetectionCanvas
                      imageUrl={prepared.previewUrl}
                      detections={visibleDetections}
                      highlightedId={highlightedId}
                      onHoverId={setHighlightedId}
                      canvasRef={canvasRef}
                    />
                  </div>
                )}
              </div>
            ) : !prepared ? (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex min-h-[380px] w-full cursor-pointer flex-col items-center justify-center rounded-ds-md border border-dashed border-white/20 bg-white/[0.02] px-6 py-12 text-center hover:border-white/40"
              >
                <SmartWasteLogo
                  tone="dark"
                  className="h-14 w-14 shrink-0 motion-safe:animate-pulse"
                />
                <span className="mt-3 text-sm text-white">
                  Loading live sample scene or select an image (max {MAX_UPLOAD_MB} MB)…
                </span>
              </button>
            ) : (
              <div className="space-y-4">
                <div className="relative">
                  {isRunning && (
                    <div className="absolute inset-0 z-10 flex items-center justify-center rounded-ds-sm bg-black/55 backdrop-blur-[2px]">
                      <div className="inline-flex items-center gap-2.5 rounded-ds-pill border border-white/20 bg-ds-primary px-4 py-2 text-xs font-medium text-white">
                        <SmartWasteLogo
                          tone="dark"
                          className="h-5 w-5 shrink-0 motion-safe:animate-pulse"
                        />
                        Running live YOLOv8n inference…
                      </div>
                    </div>
                  )}

                  {!result ? (
                    <img
                      src={prepared.previewUrl}
                      alt="Waste scene preview"
                      className="max-h-[500px] w-full rounded-ds-sm bg-black/40 object-contain outline outline-1 -outline-offset-1 outline-white/10"
                    />
                  ) : viewMode === "split" ? (
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <div className="mb-1.5 font-mono-label text-xs uppercase text-ds-muted">
                          Original
                        </div>
                        <img
                          src={prepared.previewUrl}
                          alt="Original waste input"
                          className="h-auto max-h-[420px] w-full rounded-ds-sm bg-black/40 object-contain outline outline-1 -outline-offset-1 outline-white/10"
                        />
                      </div>
                      <div>
                        <div className="mb-1.5 font-mono-label text-xs uppercase tabular-nums text-ds-pale-green">
                          Detections ({visibleDetections.length})
                        </div>
                        <DetectionCanvas
                          imageUrl={prepared.previewUrl}
                          detections={visibleDetections}
                          highlightedId={highlightedId}
                          onHoverId={setHighlightedId}
                          canvasRef={canvasRef}
                        />
                      </div>
                    </div>
                  ) : viewMode === "original" ? (
                    <img
                      src={prepared.previewUrl}
                      alt="Original waste input"
                      className="h-auto max-h-[520px] w-full rounded-ds-sm bg-black/40 object-contain outline outline-1 -outline-offset-1 outline-white/10"
                    />
                  ) : (
                    <DetectionCanvas
                      imageUrl={prepared.previewUrl}
                      detections={visibleDetections}
                      highlightedId={highlightedId}
                      onHoverId={setHighlightedId}
                      canvasRef={canvasRef}
                    />
                  )}
                </div>

                {/* Bottom Action & Hint Bar */}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <button
                      type="button"
                      disabled={isRunning || !canRunInference}
                      onClick={handleRunClick}
                      className="inline-flex items-center gap-2 rounded-ds-pill bg-ds-canvas ps-4 pe-5 py-2 text-xs font-medium text-ds-primary transition-[scale,opacity] duration-150 ease-out hover:opacity-90 enabled:active:scale-[0.96] disabled:opacity-40 sm:text-sm"
                    >
                      <ScanSearch
                        className="h-4 w-4 shrink-0"
                        strokeWidth={2}
                        absoluteStrokeWidth
                        aria-hidden="true"
                      />
                      {result ? "Re-run Live Model" : "Run Detection"}
                    </button>

                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-ds-pill border border-ds-border-control-dark ps-3.5 pe-4 py-2 text-xs font-medium text-white/90 transition-[scale,color,background-color,border-color] duration-150 ease-out hover:bg-white/10 enabled:active:scale-[0.96]"
                    >
                      <Upload
                        className="h-3.5 w-3.5 shrink-0"
                        strokeWidth={2}
                        absoluteStrokeWidth
                        aria-hidden="true"
                      />
                      Upload image
                    </button>
                  </div>

                  <span className="min-w-0 break-all font-mono text-xs text-ds-muted">
                    Hover image or select a row · {prepared.filename}
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Right: Structured Inspector Console */}
          <div className="flex flex-col justify-between p-5 sm:p-7">
            <div className="space-y-5">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono-label text-xs uppercase text-ds-muted">
                    Live Model Output
                  </span>
                  {result && (
                    <span className="rounded-ds-xs bg-ds-deep-green px-2 py-0.5 font-mono text-xs tabular-nums text-ds-pale-green">
                      {result.inference_ms.toFixed(1)} ms
                    </span>
                  )}
                </div>

                {isPreviewModel && (
                  <div className="mt-3 rounded-ds-sm border border-ds-pale-green/25 bg-ds-deep-green/45 p-3 text-xs text-ds-pale-green">
                    <p className="font-medium text-white">
                      Pretrained YOLOv8n Preview Active
                    </p>
                    <p className="mt-1 leading-relaxed text-white/80">
                      Running live inference on waste containers. Upload your team&apos;s TACO{" "}
                      <code className="font-mono text-ds-pale-green">best.pt</code> to{" "}
                      <a
                        href="https://huggingface.co/spaces/dafatsq/smartwaste-api/tree/main/models"
                        target="_blank"
                        rel="noreferrer"
                        className="underline underline-offset-2 text-ds-pale-green hover:text-white"
                      >
                        HF Spaces models/
                      </a>{" "}
                      to switch automatically to the 6-class waste model.
                    </p>
                  </div>
                )}

                {serverState.kind === "model_missing" && (
                  <div className="mt-3 flex items-start gap-2.5 rounded-ds-sm border border-ds-status-warning-border-dark bg-ds-status-warning-bg-dark p-3 text-xs text-ds-status-warning-text-dark">
                    <AlertTriangle
                      className="mt-0.5 h-4 w-4 shrink-0 text-ds-status-warning-dark"
                      strokeWidth={2}
                      absoluteStrokeWidth
                      aria-hidden="true"
                    />
                    <p>
                      Model checkpoint missing. Upload{" "}
                      <code className="font-mono">best.onnx</code> or{" "}
                      <code className="font-mono">best.pt</code> to{" "}
                      <a
                        href="https://huggingface.co/spaces/dafatsq/smartwaste-api/tree/main/models"
                        target="_blank"
                        rel="noreferrer"
                        className="underline underline-offset-2 hover:text-white"
                      >
                        Hugging Face Spaces models/
                      </a>{" "}
                      to enable detection.
                    </p>
                  </div>
                )}

                {serverState.kind === "waking" && (
                  <div className="mt-3 flex items-center gap-2 rounded-ds-sm border border-ds-status-warning-border-dark bg-ds-status-warning-bg-dark p-3 text-xs text-ds-status-warning-text-dark">
                    <Loader2
                      className="h-3.5 w-3.5 shrink-0 motion-safe:animate-spin text-ds-status-warning-dark"
                      aria-hidden="true"
                    />
                    <span>Waking Hugging Face Space (attempt {serverState.attempt})…</span>
                  </div>
                )}

                <div role="alert" aria-live="assertive">
                  {errorMsg && (
                    <div className="mt-3 rounded-ds-sm border border-ds-danger-border-dark bg-ds-danger-bg-dark p-3 text-xs text-ds-danger-text-dark">
                      {errorMsg}
                    </div>
                  )}
                </div>
              </div>

              {/* 3 Telemetry Counters */}
              <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,110px),1fr))] gap-2.5">
                <div className="rounded-ds-sm border border-white/10 bg-white/[0.03] p-3">
                  <div className="font-mono-label text-xs uppercase text-ds-muted">
                    Objects
                  </div>
                  <div className="mt-1 font-display text-2xl tabular-nums text-white">
                    {result ? visibleDetections.length : "—"}
                  </div>
                </div>
                <div className="rounded-ds-sm border border-white/10 bg-white/[0.03] p-3">
                  <div className="font-mono-label text-xs uppercase text-ds-muted">
                    Classes
                  </div>
                  <div className="mt-1 font-display text-2xl tabular-nums text-white">
                    {result ? visibleSummary.activeCategories : "—"}
                  </div>
                </div>
                <div className="rounded-ds-sm border border-white/10 bg-white/[0.03] p-3">
                  <div className="font-mono-label text-xs uppercase text-ds-muted">
                    Avg Conf
                  </div>
                  <div className="mt-1 font-display text-2xl tabular-nums text-white">
                    {result && visibleDetections.length > 0
                      ? `${Math.round(visibleSummary.averageConfidence * 100)}%`
                      : "—"}
                  </div>
                </div>
              </div>

              {/* Keyboard-Accessible Hover-Synced Instance List */}
              <div>
                <div className="mb-2 flex items-center justify-between text-xs text-ds-muted">
                  <span>Detected instances</span>
                  {visibleDetections.length > 0 && (
                    <span>Focus or hover to isolate</span>
                  )}
                </div>

                {!result ? (
                  <div className="rounded-ds-sm border border-white/10 bg-white/[0.02] p-4 text-xs text-ds-muted">
                    Connecting to live Hugging Face Space to analyze the selected waste
                    scene…
                  </div>
                ) : visibleDetections.length === 0 ? (
                  <div className="rounded-ds-sm border border-white/10 bg-white/[0.02] p-4 text-xs text-ds-muted">
                    No objects at ≥ {Math.round(confidence * 100)}% confidence. Drag the
                    confidence slider lower or re-enable hidden classes.
                  </div>
                ) : (
                  <div className="overflow-hidden rounded-ds-sm border border-white/10 bg-black/25">
                    <div className="divide-y divide-white/10">
                      {(showAllInstances
                        ? visibleDetections
                        : visibleDetections.slice(0, 6)
                      ).map((det, idx) => {
                        const meta = getClassMeta(det.class_name);
                        const isHovered = highlightedId === det.id;
                        return (
                          <button
                            key={det.id}
                            type="button"
                            aria-pressed={isHovered}
                            onMouseEnter={() => setHighlightedId(det.id)}
                            onMouseLeave={() => setHighlightedId(null)}
                            onFocus={() => setHighlightedId(det.id)}
                            onBlur={() => setHighlightedId(null)}
                            onClick={() =>
                              setHighlightedId(highlightedId === det.id ? null : det.id)
                            }
                            className={`flex w-full cursor-pointer items-center justify-between gap-3 px-3.5 py-2.5 text-start text-xs transition-colors duration-100 ease-out focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ds-pale-green ${
                              isHovered ? "bg-white/15" : "hover:bg-white/[0.06]"
                            }`}
                          >
                            <div className="flex min-w-0 items-center gap-2.5">
                              <span className="font-mono text-xs tabular-nums text-ds-muted">
                                {String(idx + 1).padStart(2, "0")}
                              </span>
                              <span
                                className="h-2.5 w-2.5 shrink-0 rounded-full"
                                style={{ backgroundColor: meta.color }}
                                aria-hidden="true"
                              />
                              <span className="font-medium text-white">{meta.label}</span>
                            </div>
                            <div className="flex shrink-0 items-center gap-3">
                              <span className="hidden font-mono text-xs tabular-nums text-ds-muted sm:inline">
                                [{det.bbox.map((v) => Math.round(v)).join(",")}]
                              </span>
                              <span className="font-mono font-medium tabular-nums text-ds-pale-green">
                                {(det.confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          </button>
                        );
                      })}
                    </div>

                    {visibleDetections.length > 6 && (
                      <button
                        type="button"
                        aria-expanded={showAllInstances}
                        onClick={() => setShowAllInstances((prev) => !prev)}
                        className="flex w-full items-center justify-center gap-1.5 border-t border-white/10 bg-white/[0.04] px-3.5 py-2 text-xs font-medium text-ds-pale-green transition-colors duration-150 ease-out hover:bg-white/10"
                      >
                        {showAllInstances ? (
                          <>
                            <ChevronUp
                              className="h-3.5 w-3.5 shrink-0"
                              strokeWidth={2}
                              absoluteStrokeWidth
                              aria-hidden="true"
                            />
                            Show fewer instances
                          </>
                        ) : (
                          <>
                            <ChevronDown
                              className="h-3.5 w-3.5 shrink-0"
                              strokeWidth={2}
                              absoluteStrokeWidth
                              aria-hidden="true"
                            />
                            Show {visibleDetections.length - 6} more instances
                          </>
                        )}
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="mt-6 border-t border-white/10 pt-3 font-mono text-xs text-ds-muted">
              {result ? result.model : "yolov8n-smartwaste"} · 640×640 · NMS IoU 0.45
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
