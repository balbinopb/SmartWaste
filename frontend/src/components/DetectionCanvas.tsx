"use client";

import { useEffect, useRef } from "react";
import { getClassMeta, type DetectionItem } from "@/lib/types";

interface DetectionCanvasProps {
  imageUrl: string;
  detections: DetectionItem[];
  highlightedId: number | null;
  canvasRef?: React.RefObject<HTMLCanvasElement | null>;
}

export function DetectionCanvas({
  imageUrl,
  detections,
  highlightedId,
  canvasRef,
}: DetectionCanvasProps) {
  const internalRef = useRef<HTMLCanvasElement | null>(null);
  const resolvedRef = canvasRef ?? internalRef;

  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";

    img.onload = () => {
      if (cancelled) return;
      const canvas = resolvedRef.current;
      if (!canvas) return;

      const width = img.naturalWidth;
      const height = img.naturalHeight;
      canvas.width = width;
      canvas.height = height;

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0, width, height);

      const scaleFactor = Math.max(1, Math.min(width, height) / 600);
      const baseStroke = Math.round(2.5 * scaleFactor);
      const fontSize = Math.max(13, Math.round(14 * scaleFactor));

      // Draw non-highlighted boxes first so highlighted box renders on top
      const ordered = [...detections].sort((a, b) => {
        if (a.id === highlightedId) return 1;
        if (b.id === highlightedId) return -1;
        return 0;
      });

      for (const det of ordered) {
        const [x1, y1, x2, y2] = det.bbox;
        const boxW = Math.max(1, x2 - x1);
        const boxH = Math.max(1, y2 - y1);
        const meta = getClassMeta(det.class_name);
        const isHighlighted = highlightedId === det.id;
        const isDimmed = highlightedId !== null && !isHighlighted;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.35 : 1.0;

        // Subtle fill on highlight
        if (isHighlighted) {
          ctx.fillStyle = `${meta.color}28`;
          ctx.fillRect(x1, y1, boxW, boxH);
        }

        // Bounding box
        ctx.lineWidth = isHighlighted ? baseStroke * 1.8 : baseStroke;
        ctx.strokeStyle = meta.color;
        ctx.strokeRect(x1, y1, boxW, boxH);

        // Label badge
        const text = `${meta.label} ${(det.confidence * 100).toFixed(0)}%`;
        ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
        const metrics = ctx.measureText(text);
        const padX = Math.round(7 * scaleFactor);
        const padY = Math.round(4 * scaleFactor);
        const labelH = fontSize + padY * 2;
        const labelW = metrics.width + padX * 2;

        const labelX = Math.max(0, Math.min(x1, width - labelW));
        const labelY = y1 - labelH >= 0 ? y1 - labelH : Math.min(height - labelH, y1);

        ctx.fillStyle = meta.color;
        ctx.fillRect(labelX, labelY, labelW, labelH);

        ctx.fillStyle = "#ffffff";
        ctx.textBaseline = "middle";
        ctx.fillText(text, labelX + padX, labelY + labelH / 2);

        ctx.restore();
      }
    };

    img.src = imageUrl;
    return () => {
      cancelled = true;
    };
  }, [imageUrl, detections, highlightedId, resolvedRef]);

  return (
    <canvas
      ref={resolvedRef}
      className="h-auto w-full rounded-xl border border-[#e5ece7] bg-[#f4f8f5]"
      aria-label="Annotated waste detection preview"
    />
  );
}
