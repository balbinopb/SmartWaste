import { summarizeDetections, type DetectionItem } from "./types";

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function downloadCanvasPng(canvas: HTMLCanvasElement | null, baseName = "smartwaste_result") {
  if (!canvas) return;
  canvas.toBlob((blob) => {
    if (!blob) return;
    triggerDownload(blob, `${baseName}.png`);
  }, "image/png");
}

export function downloadDetectionsCsv(
  detections: DetectionItem[],
  meta: { filename: string; threshold: number; inferenceMs: number }
) {
  const header = [
    "id",
    "filename",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "threshold",
    "inference_ms",
  ];

  const rows = detections.map((d) => [
    d.id,
    `"${meta.filename.replace(/"/g, '""')}"`,
    d.class_name,
    d.confidence.toFixed(4),
    d.bbox[0].toFixed(1),
    d.bbox[1].toFixed(1),
    d.bbox[2].toFixed(1),
    d.bbox[3].toFixed(1),
    meta.threshold.toFixed(2),
    meta.inferenceMs.toFixed(1),
  ]);

  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  triggerDownload(
    new Blob([csv], { type: "text/csv;charset=utf-8;" }),
    `smartwaste_summary_${Date.now()}.csv`
  );
}

export function downloadDetectionsJson(
  detections: DetectionItem[],
  meta: { filename: string; threshold: number; inferenceMs: number; model: string }
) {
  const { counts, averageConfidence, activeCategories } = summarizeDetections(detections);
  const payload = {
    generated_at: new Date().toISOString(),
    filename: meta.filename,
    model: meta.model,
    confidence_threshold: meta.threshold,
    inference_ms: meta.inferenceMs,
    summary: {
      total_objects: detections.length,
      categories_found: activeCategories,
      average_confidence: Number(averageConfidence.toFixed(4)),
      counts_by_class: counts,
    },
    detections,
  };
  triggerDownload(
    new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
    `smartwaste_summary_${Date.now()}.json`
  );
}
