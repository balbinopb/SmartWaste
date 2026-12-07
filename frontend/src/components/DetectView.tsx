"use client";

/* eslint-disable @next/next/no-img-element */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Download,
  FileJson,
  FileSpreadsheet,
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
  summarizeDetections,
  WASTE_CLASSES,
  type DetectionItem,
  type DetectResponse,
  type HistoryEntry,
  type ServerState,
} from "@/lib/types";
import { CameraCapture } from "./CameraCapture";
import { DetectionCanvas } from "./DetectionCanvas";

interface DetectViewProps {
  serverState: ServerState;
  onAddHistory: (entry: HistoryEntry) => void;
}

export function DetectView({ serverState, onAddHistory }: DetectViewProps) {
  const [inputMode, setInputMode] = useState<"upload" | "camera">("upload");
  const [prepared, setPrepared] = useState<PreparedImage | null>(null);
  const [confidence, setConfidence] = useState<number>(0.25);
  const [isDragging, setIsDragging] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [highlightedId, setHighlightedId] = useState<number | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Revoke object URLs on replacement/unmount
  useEffect(() => {
    const url = prepared?.previewUrl;
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [prepared?.previewUrl]);

  const filteredDetections: DetectionItem[] = useMemo(() => {
    if (!result) return [];
    return result.detections.filter((d) => d.confidence >= confidence);
  }, [result, confidence]);

  const summary = useMemo(
    () => summarizeDetections(filteredDetections),
    [filteredDetections]
  );

  const handleFile = async (file: File) => {
    setErrorMsg(null);
    setResult(null);
    setHighlightedId(null);
    try {
      const next = await prepareImageForDetection(file);
      setPrepared(next);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not read image.");
    }
  };

  const runDetectionOnBlob = useCallback(
    async (
      blob: Blob,
      filename: string,
      source: "upload" | "camera",
      previewUrlOverride?: string
    ) => {
      setErrorMsg(null);
      setIsRunning(true);
      setHighlightedId(null);

      try {
        // Ask backend for all candidates >= 0.05 so slider filtering is instant on the client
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

  const handleRunClick = async () => {
    if (!prepared) return;
    try {
      await runDetectionOnBlob(prepared.blob, prepared.filename, "upload");
    } catch {
      // Error already surfaced in UI
    }
  };

  const handleCameraFrame = useCallback(
    async (blob: Blob, filename: string, previewUrl: string) => {
      await runDetectionOnBlob(blob, filename, "camera", previewUrl);
    },
    [runDetectionOnBlob]
  );

  const canRunInference = serverState.kind === "ready";

  return (
    <div className="space-y-6">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-[22px] border border-[#dcebe0] bg-gradient-to-br from-[#e5f4eb] via-[#f1f7ef] to-[#f8faf5] p-6 sm:p-8 shadow-sm">
        <div className="pointer-events-none absolute -right-12 -top-24 h-56 w-56 rounded-full border border-[#b9dac5] shadow-[0_0_0_24px_rgba(212,234,220,0.35),0_0_0_52px_rgba(212,234,220,0.18)]" />
        <p className="relative text-[11px] font-bold uppercase tracking-[0.14em] text-[#13845d]">
          Computer Vision Inference
        </p>
        <h1 className="relative mt-1.5 text-2xl font-extrabold text-[#18352a] sm:text-3xl">
          Waste Detection
        </h1>
        <p className="relative mt-2 max-w-2xl text-sm leading-relaxed text-[#5c7166]">
          Upload a waste photo or use your camera. Predictions are fetched once from your
          Hugging Face Space API, and dragging the confidence slider filters boxes and
          reports instantaneously in your browser.
        </p>
      </section>

      {/* Backend status warning */}
      {serverState.kind === "model_missing" && (
        <div className="flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">Trained model checkpoint not found on the backend</p>
            <p className="mt-0.5 text-xs text-amber-800">
              {serverState.health.message ??
                "Place your trained best.onnx or best.pt inside backend/models/ and restart the Hugging Face Space to enable inference."}
            </p>
          </div>
        </div>
      )}

      {serverState.kind === "waking" && (
        <div className="flex items-center gap-3 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <Loader2 className="h-4 w-4 animate-spin text-amber-600" />
          <span>
            Waking up the Hugging Face Space container (attempt {serverState.attempt})…
            First request after 48h of inactivity takes ~20–40 seconds.
          </span>
        </div>
      )}

      {serverState.kind === "offline" && (
        <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
          <div>
            <p className="font-semibold">AI backend unreachable</p>
            <p className="mt-0.5 text-xs text-rose-800">
              {serverState.error}. Verify the FastAPI server is running or check{" "}
              <code className="font-mono">NEXT_PUBLIC_API_URL</code>.
            </p>
          </div>
        </div>
      )}

      {/* Input + Controls */}
      <div className="grid gap-5 lg:grid-cols-[1.3fr_0.85fr]">
        {/* Step 01: Image Source */}
        <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-bold text-[#18352a]">
              <span className="mr-2 font-mono text-xs text-[#13845d]">01</span>
              Choose image input
            </h2>
            <div className="inline-flex rounded-xl border border-[#e5ece7] bg-[#f6f8f6] p-1">
              <button
                type="button"
                onClick={() => setInputMode("upload")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                  inputMode === "upload"
                    ? "bg-white text-[#13845d] shadow-xs"
                    : "text-[#64736b] hover:text-[#18352a]"
                }`}
              >
                <Upload className="h-3.5 w-3.5" />
                Upload
              </button>
              <button
                type="button"
                onClick={() => setInputMode("camera")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                  inputMode === "camera"
                    ? "bg-white text-[#13845d] shadow-xs"
                    : "text-[#64736b] hover:text-[#18352a]"
                }`}
              >
                <Camera className="h-3.5 w-3.5" />
                Camera
              </button>
            </div>
          </div>

          <div className="mt-4">
            {inputMode === "upload" ? (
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
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-9 text-center transition-colors ${
                  isDragging
                    ? "border-[#13845d] bg-[#edf7f0]"
                    : "border-[#bdd7c5] bg-[#fbfdfb] hover:border-[#13845d] hover:bg-[#f4faf6]"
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
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#e5f4eb] text-[#13845d]">
                  <Upload className="h-5 w-5" />
                </div>
                <p className="mt-3 text-sm font-semibold text-[#18352a]">
                  Drop an image here, or click to browse
                </p>
                <p className="mt-1 text-xs text-[#64736b]">
                  Supports JPG, PNG, or WEBP up to {MAX_UPLOAD_MB} MB (auto-resized to 1280px
                  max)
                </p>
                {prepared && (
                  <span className="mt-3 inline-flex items-center rounded-full bg-[#e7f4ec] px-3 py-1 text-xs font-medium text-[#126846]">
                    Selected: {prepared.filename} ({prepared.width} × {prepared.height})
                  </span>
                )}
              </div>
            ) : (
              <CameraCapture disabled={!canRunInference} onCaptureFrame={handleCameraFrame} />
            )}
          </div>
        </div>

        {/* Step 02: Detection Settings */}
        <div className="flex flex-col justify-between rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <div>
            <h2 className="text-sm font-bold text-[#18352a]">
              <span className="mr-2 font-mono text-xs text-[#13845d]">02</span>
              Detection settings
            </h2>

            <div className="mt-5">
              <div className="flex items-center justify-between text-xs font-semibold text-[#18352a]">
                <label htmlFor="conf-slider">Confidence threshold</label>
                <span className="rounded-md bg-[#e7f4ec] px-2 py-0.5 font-mono text-[#126846]">
                  {Math.round(confidence * 100)}%
                </span>
              </div>
              <input
                id="conf-slider"
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={confidence}
                onChange={(e) => setConfidence(Number(e.target.value))}
                className="mt-2.5 w-full accent-[#13845d]"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-[#8a9992]">
                <span>5% (more recall)</span>
                <span>50%</span>
                <span>95% (stricter)</span>
              </div>
              <p className="mt-3 text-xs leading-relaxed text-[#64736b]">
                Adjusting this slider filters detections live in your browser without
                re-running the model.
              </p>
            </div>
          </div>

          {inputMode === "upload" && (
            <button
              type="button"
              disabled={!prepared || isRunning || !canRunInference}
              onClick={handleRunClick}
              className="mt-6 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#13845d] px-4 py-3 text-sm font-bold text-white shadow-sm hover:bg-[#0d6949] disabled:cursor-not-allowed disabled:opacity-50 transition-colors"
            >
              {isRunning ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running YOLOv8n inference…
                </>
              ) : (
                <>
                  <ScanSearch className="h-4 w-4" />
                  Run detection
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {errorMsg}
        </div>
      )}

      {/* Preview before running */}
      {prepared && !result && (
        <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
          <h3 className="text-sm font-bold text-[#18352a]">Image preview</h3>
          <div className="mt-4 grid items-center gap-6 md:grid-cols-2">
            <img
              src={prepared.previewUrl}
              alt="Uploaded waste preview"
              className="w-full rounded-xl border border-[#e5ece7] object-contain max-h-[420px] bg-[#f4f8f5]"
            />
            <div className="rounded-2xl border border-[#e5ece7] bg-[#f8fbf9] p-5">
              <h4 className="font-display text-lg font-bold text-[#18352a]">
                Ready to analyze
              </h4>
              <p className="mt-1.5 text-sm text-[#64736b]">
                Click <strong>Run detection</strong> to send this image to the SmartWaste
                API and inspect bounding boxes, waste categories, and confidence scores.
              </p>
              <dl className="mt-4 space-y-1.5 text-xs text-[#64736b]">
                <div className="flex justify-between">
                  <dt>Dimensions</dt>
                  <dd className="font-mono text-[#18352a]">
                    {prepared.width} × {prepared.height} px
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>Active threshold</dt>
                  <dd className="font-mono text-[#18352a]">{Math.round(confidence * 100)}%</dd>
                </div>
              </dl>
            </div>
          </div>
        </section>
      )}

      {/* Results Section */}
      {prepared && result && (
        <div className="space-y-6">
          {/* Side-by-side comparison */}
          <section className="grid gap-5 lg:grid-cols-2">
            <div className="rounded-2xl border border-[#e5ece7] bg-white p-4 shadow-sm">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-bold text-[#18352a]">Original image</h3>
                <span className="font-mono text-xs text-[#7c8a83]">
                  {result.image.width} × {result.image.height}
                </span>
              </div>
              <img
                src={prepared.previewUrl}
                alt="Original input"
                className="h-auto w-full rounded-xl border border-[#e5ece7] bg-[#f4f8f5]"
              />
            </div>

            <div className="rounded-2xl border border-[#e5ece7] bg-white p-4 shadow-sm">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-bold text-[#18352a]">Detection result</h3>
                <span className="rounded-full bg-[#e7f4ec] px-2.5 py-0.5 font-mono text-xs font-semibold text-[#126846]">
                  {result.inference_ms.toFixed(1)} ms · {result.runtime}
                </span>
              </div>
              <DetectionCanvas
                imageUrl={prepared.previewUrl}
                detections={filteredDetections}
                highlightedId={highlightedId}
                canvasRef={canvasRef}
              />
              <div className="mt-3 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => downloadCanvasPng(canvasRef.current, "smartwaste_annotated")}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#13845d] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#0d6949] transition-colors"
                >
                  <Download className="h-3.5 w-3.5" />
                  Annotated PNG
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadDetectionsCsv(filteredDetections, {
                      filename: prepared.filename,
                      threshold: confidence,
                      inferenceMs: result.inference_ms,
                    })
                  }
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#d6e4da] bg-white px-3.5 py-2 text-xs font-semibold text-[#18352a] hover:bg-[#f4f8f5] transition-colors"
                >
                  <FileSpreadsheet className="h-3.5 w-3.5 text-[#13845d]" />
                  Summary CSV
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadDetectionsJson(filteredDetections, {
                      filename: prepared.filename,
                      threshold: confidence,
                      inferenceMs: result.inference_ms,
                      model: result.model,
                    })
                  }
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#d6e4da] bg-white px-3.5 py-2 text-xs font-semibold text-[#18352a] hover:bg-[#f4f8f5] transition-colors"
                >
                  <FileJson className="h-3.5 w-3.5 text-[#13845d]" />
                  Report JSON
                </button>
              </div>
            </div>
          </section>

          {/* KPI Cards */}
          <section className="grid gap-4 sm:grid-cols-3">
            <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
              <div className="text-xs font-semibold text-[#64736b]">Objects detected</div>
              <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
                {filteredDetections.length}
              </div>
              <div className="mt-1 text-xs text-[#8a9992]">
                At ≥ {Math.round(confidence * 100)}% confidence ({result.detections.length}{" "}
                raw candidates)
              </div>
            </div>

            <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
              <div className="text-xs font-semibold text-[#64736b]">Categories found</div>
              <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
                {summary.activeCategories}
              </div>
              <div className="mt-1 text-xs text-[#8a9992]">Of 6 supported TACO classes</div>
            </div>

            <div className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
              <div className="text-xs font-semibold text-[#64736b]">Average confidence</div>
              <div className="mt-1.5 font-display text-3xl font-extrabold text-[#18352a]">
                {filteredDetections.length > 0
                  ? `${(summary.averageConfidence * 100).toFixed(1)}%`
                  : "—"}
              </div>
              <div className="mt-1 text-xs text-[#8a9992]">
                Inference time: {result.inference_ms.toFixed(1)} ms
              </div>
            </div>
          </section>

          {/* Per-category chips */}
          <section className="rounded-2xl border border-[#e5ece7] bg-white p-5 shadow-sm">
            <h3 className="text-sm font-bold text-[#18352a]">Per-category counts</h3>
            <div className="mt-3 flex flex-wrap gap-2">
              {WASTE_CLASSES.map((cls) => {
                const meta = getClassMeta(cls);
                const count = summary.counts[cls] ?? 0;
                return (
                  <span
                    key={cls}
                    className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${
                      count > 0
                        ? "border-[#cfe3d5] bg-[#f4f8f5] text-[#18352a]"
                        : "border-[#eef2ef] bg-[#fafbfa] text-[#98a69f]"
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: meta.color, opacity: count > 0 ? 1 : 0.35 }}
                    />
                    {meta.label}: <strong className="font-mono">{count}</strong>
                  </span>
                );
              })}
            </div>

            {/* Prediction Table */}
            <h3 className="mt-6 text-sm font-bold text-[#18352a]">
              Prediction details{" "}
              <span className="font-normal text-xs text-[#64736b]">
                (hover a row to highlight on image)
              </span>
            </h3>
            {filteredDetections.length === 0 ? (
              <p className="mt-3 rounded-xl border border-[#e5ece7] bg-[#f8fbf9] px-4 py-3 text-sm text-[#64736b]">
                No waste objects meet the {Math.round(confidence * 100)}% confidence
                threshold. Try lowering the confidence slider above.
              </p>
            ) : (
              <div className="mt-3 overflow-x-auto rounded-xl border border-[#e5ece7]">
                <table className="w-full text-left text-sm">
                  <thead className="bg-[#f6f8f6] text-xs font-semibold uppercase tracking-wide text-[#64736b]">
                    <tr>
                      <th className="px-4 py-2.5">#</th>
                      <th className="px-4 py-2.5">Category</th>
                      <th className="px-4 py-2.5">Confidence</th>
                      <th className="px-4 py-2.5">Bounding Box (x1, y1, x2, y2)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#eef3ef]">
                    {filteredDetections.map((det, idx) => {
                      const meta = getClassMeta(det.class_name);
                      const isActive = highlightedId === det.id;
                      return (
                        <tr
                          key={det.id}
                          onMouseEnter={() => setHighlightedId(det.id)}
                          onMouseLeave={() => setHighlightedId(null)}
                          className={`cursor-pointer transition-colors ${
                            isActive ? "bg-[#edf7f0]" : "hover:bg-[#f8fbf9]"
                          }`}
                        >
                          <td className="px-4 py-2.5 font-mono text-xs text-[#64736b]">
                            {idx + 1}
                          </td>
                          <td className="px-4 py-2.5">
                            <span
                              className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold"
                              style={{ backgroundColor: meta.bg, color: meta.color }}
                            >
                              <span
                                className="h-1.5 w-1.5 rounded-full"
                                style={{ backgroundColor: meta.color }}
                              />
                              {meta.label}
                            </span>
                          </td>
                          <td className="px-4 py-2.5">
                            <div className="flex items-center gap-2.5">
                              <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[#e7efea]">
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${Math.round(det.confidence * 100)}%`,
                                    backgroundColor: meta.color,
                                  }}
                                />
                              </div>
                              <span className="font-mono text-xs font-semibold text-[#18352a]">
                                {(det.confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs text-[#54665d]">
                            ({det.bbox.map((v) => Math.round(v)).join(", ")})
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
