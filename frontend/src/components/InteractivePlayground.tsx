"use client";

/* eslint-disable @next/next/no-img-element */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Columns2,
  Download,
  FileJson,
  FileSpreadsheet,
  Image as ImageIcon,
  Loader2,
  ScanSearch,
  Sparkles,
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

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const autoLoadedRef = useRef(false);

  // Clean up blob preview URLs (skip static /samples/ paths)
  useEffect(() => {
    const url = prepared?.previewUrl;
    return () => {
      if (url && url.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [prepared?.previewUrl]);

  // All detections meeting the confidence slider
  const thresholdDetections: DetectionItem[] = useMemo(() => {
    if (!result) return [];
    return result.detections.filter((d) => d.confidence >= confidence);
  }, [result, confidence]);

  // Dynamic class pills: show detected classes when running COCO preview, or all 6 TACO classes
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
        // Error already displayed
      }
    },
    [runDetectionOnBlob, serverState.kind]
  );

  // Auto-run the first sample photo once the API reports ready so visitors immediately see real detections!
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

  return (
    <section id="playground" className="scroll-mt-24">
      <div className="overflow-hidden rounded-ds-lg bg-ds-primary text-ds-on-dark">
        {/* Top Console Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 px-5 py-4 sm:px-7">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5 font-mono-label text-[11px] uppercase text-ds-pale-green">
              <Sparkles className="h-3.5 w-3.5" />
              Live Interactive Playground
            </span>
            <div className="inline-flex rounded-ds-pill border border-white/15 bg-white/5 p-0.5">
              <button
                type="button"
                onClick={() => setInputMode("upload")}
                className={`inline-flex items-center gap-1.5 rounded-ds-pill px-3.5 py-1.5 text-xs font-medium transition-colors ${
                  inputMode === "upload"
                    ? "bg-ds-canvas text-ds-primary"
                    : "text-white/70 hover:text-white"
                }`}
              >
                <Upload className="h-3.5 w-3.5" />
                Samples &amp; Upload
              </button>
              <button
                type="button"
                onClick={() => setInputMode("camera")}
                className={`inline-flex items-center gap-1.5 rounded-ds-pill px-3.5 py-1.5 text-xs font-medium transition-colors ${
                  inputMode === "camera"
                    ? "bg-ds-canvas text-ds-primary"
                    : "text-white/70 hover:text-white"
                }`}
              >
                <Camera className="h-3.5 w-3.5" />
                Live Camera
              </button>
            </div>
          </div>

          {/* Live Confidence Slider + View Mode */}
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-3">
              <label
                htmlFor="playground-conf"
                className="font-mono-label text-[11px] uppercase text-ds-muted"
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
              <div className="inline-flex rounded-ds-pill border border-white/15 bg-white/5 p-0.5 text-xs">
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
                    onClick={() => setViewMode(id)}
                    className={`inline-flex items-center gap-1 rounded-ds-pill px-2.5 py-1 transition-colors ${
                      viewMode === id
                        ? "bg-white/15 text-white"
                        : "text-white/60 hover:text-white"
                    }`}
                  >
                    <Icon className="h-3 w-3" />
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
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono-label text-[11px] uppercase text-ds-muted">
                Pick a waste scene to test immediately, or upload your own photo
              </span>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-white/25 bg-white/10 px-3.5 py-1 text-xs font-medium text-white transition-colors hover:bg-white/20"
              >
                <Upload className="h-3 w-3" />
                Upload Your Photo
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {SAMPLE_SCENES.map((scene) => {
                const selected = activeSampleId === scene.id;
                return (
                  <button
                    key={scene.id}
                    type="button"
                    onClick={() => void selectSampleScene(scene, true)}
                    className={`group relative overflow-hidden rounded-ds-sm border text-left transition-all ${
                      selected
                        ? "border-ds-pale-green ring-1 ring-ds-pale-green"
                        : "border-white/15 opacity-80 hover:border-white/40 hover:opacity-100"
                    }`}
                  >
                    <div className="aspect-[16/10] w-full overflow-hidden bg-black">
                      <img
                        src={scene.path}
                        alt={scene.title}
                        className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                      />
                    </div>
                    <div className="bg-ds-primary/95 px-2.5 py-2">
                      <div className="flex items-center justify-between gap-1">
                        <span className="truncate text-xs font-medium text-white">
                          {scene.title}
                        </span>
                        {selected && (
                          <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-ds-pale-green" />
                        )}
                      </div>
                      <p className="truncate text-[10px] text-ds-muted">{scene.subtitle}</p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Interactive Class Filter Bar + Exports */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-black/15 px-5 py-3 sm:px-7">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 font-mono-label text-[10px] uppercase text-ds-muted">
              Toggle classes:
            </span>
            {chipClasses.map((cls) => {
              const meta = getClassMeta(cls);
              const enabled = !hiddenClasses.has(cls);
              const count = thresholdSummary.counts[cls] ?? 0;
              return (
                <button
                  key={cls}
                  type="button"
                  onClick={() => toggleClassFilter(cls)}
                  className={`inline-flex items-center gap-1.5 rounded-ds-xl border px-2.5 py-1 text-xs transition-all ${
                    enabled
                      ? "border-white/25 bg-white/10 text-white"
                      : "border-white/10 bg-transparent text-white/40 line-through"
                  }`}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: meta.color, opacity: enabled ? 1 : 0.35 }}
                  />
                  <span>{meta.label}</span>
                  {result && (
                    <span className="font-mono text-[10px] text-white/75">{count}</span>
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
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-white/20 px-3 py-1 text-xs text-white transition-colors hover:bg-white/10"
              >
                <Download className="h-3 w-3" />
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
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-white/20 px-3 py-1 text-xs text-white transition-colors hover:bg-white/10"
              >
                <FileSpreadsheet className="h-3 w-3" />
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
                className="inline-flex items-center gap-1.5 rounded-ds-pill border border-white/20 px-3 py-1 text-xs text-white transition-colors hover:bg-white/10"
              >
                <FileJson className="h-3 w-3" />
                JSON
              </button>
            </div>
          )}
        </div>

        {/* Main Interactive Stage Grid */}
        <div className="grid lg:grid-cols-[1.6fr_0.9fr]">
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
            className={`relative border-b border-white/10 p-5 sm:p-7 lg:border-b-0 lg:border-r transition-colors ${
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
                      <span className="font-mono text-ds-pale-green">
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
              <div
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                className="flex min-h-[380px] cursor-pointer flex-col items-center justify-center rounded-ds-md border border-dashed border-white/20 bg-white/[0.02] px-6 py-12 text-center hover:border-white/40"
              >
                <Loader2 className="h-6 w-6 animate-spin text-ds-pale-green" />
                <p className="mt-3 text-sm text-white">
                  Loading live sample scene or drop your own photo (max {MAX_UPLOAD_MB} MB)…
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="relative">
                  {isRunning && (
                    <div className="absolute inset-0 z-10 flex items-center justify-center rounded-ds-sm bg-black/55 backdrop-blur-[2px]">
                      <div className="inline-flex items-center gap-2.5 rounded-ds-pill bg-ds-primary px-4 py-2 text-xs font-medium text-white border border-white/20">
                        <Loader2 className="h-4 w-4 animate-spin text-ds-pale-green" />
                        Running live YOLOv8n inference…
                      </div>
                    </div>
                  )}

                  {!result ? (
                    <img
                      src={prepared.previewUrl}
                      alt="Waste preview"
                      className="max-h-[500px] w-full rounded-ds-sm bg-black/40 object-contain"
                    />
                  ) : viewMode === "split" ? (
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <div className="mb-1.5 font-mono-label text-[10px] uppercase text-ds-muted">
                          Original
                        </div>
                        <img
                          src={prepared.previewUrl}
                          alt="Original input"
                          className="h-auto max-h-[420px] w-full rounded-ds-sm bg-black/40 object-contain"
                        />
                      </div>
                      <div>
                        <div className="mb-1.5 font-mono-label text-[10px] uppercase text-ds-pale-green">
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
                      alt="Original input"
                      className="h-auto max-h-[520px] w-full rounded-ds-sm bg-black/40 object-contain"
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
                      className="inline-flex items-center gap-2 rounded-ds-pill bg-ds-canvas px-5 py-2 text-xs font-medium text-ds-primary transition-opacity hover:opacity-90 disabled:opacity-40 sm:text-sm"
                    >
                      <ScanSearch className="h-4 w-4" />
                      {result ? "Re-run Live Model" : "Run Detection"}
                    </button>

                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-ds-pill border border-white/20 px-4 py-2 text-xs font-medium text-white/85 transition-colors hover:bg-white/10"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      Upload Own Image
                    </button>
                  </div>

                  <span className="font-mono text-[11px] text-ds-muted">
                    Hover objects directly on the image to inspect · {prepared.filename}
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
                  <span className="font-mono-label text-[11px] uppercase text-ds-muted">
                    Live Model Output
                  </span>
                  {result && (
                    <span className="rounded-ds-pill bg-ds-deep-green px-2.5 py-0.5 font-mono text-[11px] text-ds-pale-green">
                      {result.inference_ms.toFixed(1)} ms
                    </span>
                  )}
                </div>

                {isPreviewModel && (
                  <div className="mt-3 rounded-ds-sm border border-ds-pale-green/25 bg-ds-deep-green/45 p-3 text-xs text-ds-pale-green">
                    <p className="font-medium text-white">
                      Pretrained YOLOv8n Preview Active
                    </p>
                    <p className="mt-0.5 text-[11px] text-white/75">
                      Running real live inference on waste containers. Upload your team&apos;s
                      TACO <code className="font-mono text-ds-pale-green">best.pt</code> to{" "}
                      <code className="font-mono">models/</code> to switch to the 6-class
                      waste model automatically.
                    </p>
                  </div>
                )}

                {serverState.kind === "model_missing" && (
                  <div className="mt-3 flex items-start gap-2.5 rounded-ds-sm border border-amber-400/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <p>Upload `best.onnx` or `best.pt` to enable detection.</p>
                  </div>
                )}

                {serverState.kind === "waking" && (
                  <div className="mt-3 flex items-center gap-2 rounded-ds-sm border border-amber-400/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                    <span>Waking Hugging Face Space (attempt {serverState.attempt})…</span>
                  </div>
                )}

                {errorMsg && (
                  <div className="mt-3 rounded-ds-sm border border-ds-coral/40 bg-ds-coral/15 p-3 text-xs text-ds-coral-soft">
                    {errorMsg}
                  </div>
                )}
              </div>

              {/* 3 Telemetry Counters */}
              <div className="grid grid-cols-3 gap-2.5">
                <div className="rounded-ds-sm border border-white/10 bg-white/[0.03] p-3">
                  <div className="font-mono-label text-[10px] uppercase text-ds-muted">
                    Objects
                  </div>
                  <div className="mt-1 font-display text-2xl text-white">
                    {result ? visibleDetections.length : "—"}
                  </div>
                </div>
                <div className="rounded-ds-sm border border-white/10 bg-white/[0.03] p-3">
                  <div className="font-mono-label text-[10px] uppercase text-ds-muted">
                    Classes
                  </div>
                  <div className="mt-1 font-display text-2xl text-white">
                    {result ? visibleSummary.activeCategories : "—"}
                  </div>
                </div>
                <div className="rounded-ds-sm border border-white/10 bg-white/[0.03] p-3">
                  <div className="font-mono-label text-[10px] uppercase text-ds-muted">
                    Avg Conf
                  </div>
                  <div className="mt-1 font-display text-2xl text-white">
                    {result && visibleDetections.length > 0
                      ? `${Math.round(visibleSummary.averageConfidence * 100)}%`
                      : "—"}
                  </div>
                </div>
              </div>

              {/* Hover-Synced Instance List */}
              <div>
                <div className="mb-2 flex items-center justify-between text-xs text-ds-muted">
                  <span>Detected instances</span>
                  {visibleDetections.length > 0 && (
                    <span className="text-[11px]">Hover box or row to isolate</span>
                  )}
                </div>

                {!result ? (
                  <div className="rounded-ds-sm border border-white/10 bg-white/[0.02] p-4 text-xs text-ds-muted">
                    Connecting to live Hugging Face Space to analyze the selected waste
                    scene…
                  </div>
                ) : visibleDetections.length === 0 ? (
                  <div className="rounded-ds-sm border border-white/10 bg-white/[0.02] p-4 text-xs text-ds-muted">
                    No objects at ≥ {Math.round(confidence * 100)}% confidence. Try dragging
                    the slider lower.
                  </div>
                ) : (
                  <div className="max-h-[300px] divide-y divide-white/10 overflow-y-auto rounded-ds-sm border border-white/10 bg-black/25">
                    {visibleDetections.map((det, idx) => {
                      const meta = getClassMeta(det.class_name);
                      const isHovered = highlightedId === det.id;
                      return (
                        <div
                          key={det.id}
                          onMouseEnter={() => setHighlightedId(det.id)}
                          onMouseLeave={() => setHighlightedId(null)}
                          className={`flex cursor-pointer items-center justify-between gap-3 px-3.5 py-2.5 text-xs transition-colors ${
                            isHovered ? "bg-white/15" : "hover:bg-white/[0.06]"
                          }`}
                        >
                          <div className="flex min-w-0 items-center gap-2.5">
                            <span className="font-mono text-[10px] text-ds-muted">
                              {String(idx + 1).padStart(2, "0")}
                            </span>
                            <span
                              className="h-2.5 w-2.5 shrink-0 rounded-full"
                              style={{ backgroundColor: meta.color }}
                            />
                            <span className="truncate font-medium text-white">
                              {meta.label}
                            </span>
                          </div>
                          <div className="flex shrink-0 items-center gap-3">
                            <span className="hidden font-mono text-[10px] text-ds-muted sm:inline">
                              [{det.bbox.map((v) => Math.round(v)).join(",")}]
                            </span>
                            <span className="font-mono font-medium text-ds-pale-green">
                              {(det.confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            <div className="mt-6 border-t border-white/10 pt-3 font-mono text-[11px] text-ds-muted">
              {result ? result.model : "yolov8n-smartwaste"} · 640×640 · NMS IoU 0.45
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
