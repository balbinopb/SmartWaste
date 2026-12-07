export const WASTE_CLASSES = [
  "plastic_bottle",
  "plastic_bag_wrapper",
  "can",
  "paper_carton",
  "glass",
  "plastic_cup_container",
] as const;

export type WasteClass = (typeof WASTE_CLASSES)[number];

export const CLASS_META: Record<
  string,
  { label: string; color: string; bg: string; short: string }
> = {
  plastic_bottle: {
    label: "Plastic Bottle",
    short: "Bottle",
    color: "#0f766e",
    bg: "#ccfbf1",
  },
  plastic_bag_wrapper: {
    label: "Plastic Bag / Wrapper",
    short: "Wrapper",
    color: "#b45309",
    bg: "#fef3c7",
  },
  can: {
    label: "Can",
    short: "Can",
    color: "#1d4ed8",
    bg: "#dbeafe",
  },
  paper_carton: {
    label: "Paper / Carton",
    short: "Paper",
    color: "#7c2d12",
    bg: "#ffedd5",
  },
  glass: {
    label: "Glass",
    short: "Glass",
    color: "#15803d",
    bg: "#dcfce7",
  },
  plastic_cup_container: {
    label: "Plastic Cup / Container",
    short: "Cup",
    color: "#6d28d9",
    bg: "#ede9fe",
  },
};

export function getClassMeta(className: string) {
  return (
    CLASS_META[className] ?? {
      label: className.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      short: className,
      color: "#13845d",
      bg: "#e5f4eb",
    }
  );
}

export interface HealthResponse {
  status: "ok" | "degraded" | string;
  model_loaded: boolean;
  model: string;
  runtime: string | null;
  input_size: number;
  classes: string[];
  message: string | null;
}

export interface DetectionItem {
  id: number;
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2]
}

export interface DetectResponse {
  image: {
    width: number;
    height: number;
  };
  inference_ms: number;
  model: string;
  runtime: string;
  detections: DetectionItem[];
}

export interface HistoryEntry {
  id: string;
  filename: string;
  source: "upload" | "camera";
  timestamp: string;
  inferenceMs: number;
  thresholdUsed: number;
  detections: DetectionItem[];
}

export type ServerState =
  | { kind: "checking" }
  | { kind: "ready"; health: HealthResponse }
  | { kind: "model_missing"; health: HealthResponse }
  | { kind: "waking"; attempt: number; error?: string }
  | { kind: "offline"; error: string };

export function summarizeDetections(detections: DetectionItem[]) {
  const counts: Record<string, number> = {};
  for (const name of WASTE_CLASSES) {
    counts[name] = 0;
  }
  for (const det of detections) {
    counts[det.class_name] = (counts[det.class_name] ?? 0) + 1;
  }
  const averageConfidence =
    detections.length > 0
      ? detections.reduce((acc, d) => acc + d.confidence, 0) / detections.length
      : 0;
  const activeCategories = Object.values(counts).filter((n) => n > 0).length;
  return { counts, averageConfidence, activeCategories };
}
