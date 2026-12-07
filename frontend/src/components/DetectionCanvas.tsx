"use client";

import { useCallback, useEffect, useRef } from "react";
import { getClassMeta, type DetectionItem } from "@/lib/types";

interface DetectionCanvasProps {
  imageUrl: string;
  detections: DetectionItem[];
  highlightedId: number | null;
  onHoverId?: (id: number | null) => void;
  canvasRef?: React.RefObject<HTMLCanvasElement | null>;
}

export function DetectionCanvas({
  imageUrl,
  detections,
  highlightedId,
  onHoverId,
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

      const rootStyles = getComputedStyle(document.documentElement);
      const tokenOnDark = rootStyles.getPropertyValue("--color-ds-on-dark").trim() || "#ffffff";
      const tokenPrimary = rootStyles.getPropertyValue("--color-ds-primary").trim() || "#17171c";

      const scaleFactor = Math.max(1, Math.min(width, height) / 600);
      const baseStroke = Math.round(2.5 * scaleFactor);
      const fontSize = Math.max(13, Math.round(14 * scaleFactor));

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
        ctx.globalAlpha = isDimmed ? 0.28 : 1.0;

        // Soft SAM-style translucent selection tint inside every detected object
        ctx.fillStyle = isHighlighted ? `${meta.color}44` : `${meta.color}1f`;
        ctx.fillRect(x1, y1, boxW, boxH);

        // Crisp bounding border
        ctx.lineWidth = isHighlighted ? baseStroke * 1.9 : baseStroke;
        ctx.strokeStyle = meta.color;
        ctx.strokeRect(x1, y1, boxW, boxH);

        // Corner accent ticks for highlighted object
        if (isHighlighted) {
          const tick = Math.min(20 * scaleFactor, boxW * 0.25, boxH * 0.25);
          ctx.lineWidth = baseStroke * 2.4;
          ctx.strokeStyle = tokenOnDark;
          ctx.beginPath();
          ctx.moveTo(x1, y1 + tick);
          ctx.lineTo(x1, y1);
          ctx.lineTo(x1 + tick, y1);
          ctx.moveTo(x2 - tick, y1);
          ctx.lineTo(x2, y1);
          ctx.lineTo(x2, y1 + tick);
          ctx.moveTo(x1, y2 - tick);
          ctx.lineTo(x1, y2);
          ctx.lineTo(x1 + tick, y2);
          ctx.moveTo(x2 - tick, y2);
          ctx.lineTo(x2, y2);
          ctx.lineTo(x2, y2 - tick);
          ctx.stroke();
        }

        // Label badge
        const text = `${meta.label} ${(det.confidence * 100).toFixed(0)}%`;
        ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
        const metrics = ctx.measureText(text);
        const padX = Math.round(8 * scaleFactor);
        const padY = Math.round(4 * scaleFactor);
        const labelH = fontSize + padY * 2;
        const labelW = metrics.width + padX * 2;

        const labelX = Math.max(0, Math.min(x1, width - labelW));
        const labelY = y1 - labelH >= 0 ? y1 - labelH : Math.min(height - labelH, y1);

        ctx.fillStyle = meta.color;
        ctx.fillRect(labelX, labelY, labelW, labelH);

        // Dark ink (--color-ds-primary) on bright class fills guarantees >=6.7:1 WCAG AA/AAA contrast
        ctx.fillStyle = tokenPrimary;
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

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (!onHoverId || detections.length === 0) return;
      const canvas = resolvedRef.current;
      if (!canvas || canvas.width === 0 || canvas.height === 0) return;

      const rect = canvas.getBoundingClientRect();
      // Account for object-contain letterboxing inside the element box
      const imgAspect = canvas.width / canvas.height;
      const boxAspect = rect.width / rect.height;
      let renderW = rect.width;
      let renderH = rect.height;
      let offsetX = 0;
      let offsetY = 0;
      if (boxAspect > imgAspect) {
        renderW = rect.height * imgAspect;
        offsetX = (rect.width - renderW) / 2;
      } else {
        renderH = rect.width / imgAspect;
        offsetY = (rect.height - renderH) / 2;
      }

      const relX = e.clientX - rect.left - offsetX;
      const relY = e.clientY - rect.top - offsetY;
      if (relX < 0 || relY < 0 || relX > renderW || relY > renderH) {
        onHoverId(null);
        return;
      }

      const imgX = (relX / renderW) * canvas.width;
      const imgY = (relY / renderH) * canvas.height;

      // Pick smallest matching box containing cursor
      let bestId: number | null = null;
      let bestArea = Infinity;
      for (const det of detections) {
        const [x1, y1, x2, y2] = det.bbox;
        if (imgX >= x1 && imgX <= x2 && imgY >= y1 && imgY <= y2) {
          const area = (x2 - x1) * (y2 - y1);
          if (area < bestArea) {
            bestArea = area;
            bestId = det.id;
          }
        }
      }
      onHoverId(bestId);
    },
    [detections, onHoverId, resolvedRef]
  );

  return (
    <canvas
      ref={resolvedRef}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => onHoverId?.(null)}
      className={`h-auto max-h-[520px] w-full rounded-ds-sm bg-black/40 object-contain outline outline-1 -outline-offset-1 outline-white/10 ${
        detections.length > 0 ? "cursor-crosshair" : ""
      }`}
      aria-label="Interactive annotated waste detection canvas"
    />
  );
}
