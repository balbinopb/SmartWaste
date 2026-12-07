export const WASTE_CLASSES = [
  "plastic_bottle",
  "plastic_bag_wrapper",
  "can",
  "paper_carton",
  "glass",
  "plastic_cup_container",
] as const;

export type WasteClass = (typeof WASTE_CLASSES)[number];

export interface SampleScene {
  id: string;
  title: string;
  subtitle: string;
  path: string;
  filename: string;
}

export const SAMPLE_SCENES: SampleScene[] = [
  {
    id: "canteen_table",
    title: "Cafeteria Table",
    subtitle: "Plastic cups, bottles & drink carton",
    path: "/samples/canteen_table.jpg",
    filename: "canteen_table.jpg",
  },
  {
    id: "park_mixed",
    title: "Park Walkway",
    subtitle: "Water bottles, cans & glass bottle",
    path: "/samples/park_mixed.jpg",
    filename: "park_mixed.jpg",
  },
  {
    id: "campus_bottles",
    title: "Campus Bench",
    subtitle: "Clear plastic bottles & iced cups",
    path: "/samples/campus_bottles.jpg",
    filename: "campus_bottles.jpg",
  },
  {
    id: "street_glass",
    title: "Street Curb",
    subtitle: "Glass bottles, crushed can & paper",
    path: "/samples/street_glass.jpg",
    filename: "street_glass.jpg",
  },
];

export const CLASS_META: Record<
  string,
  { label: string; color: string; lightColor: string; short: string }
> = {
  plastic_bottle: {
    label: "Plastic Bottle",
    short: "Bottle",
    color: "#34d399",
    lightColor: "#047857",
  },
  plastic_bag_wrapper: {
    label: "Plastic Bag / Wrapper",
    short: "Wrapper",
    color: "#fbbf24",
    lightColor: "#a16207",
  },
  can: {
    label: "Can",
    short: "Can",
    color: "#60a5fa",
    lightColor: "#1d4ed8",
  },
  paper_carton: {
    label: "Paper / Carton",
    short: "Paper",
    color: "#fb923c",
    lightColor: "#c2410c",
  },
  glass: {
    label: "Glass",
    short: "Glass",
    color: "#22d3ee",
    lightColor: "#0e7490",
  },
  plastic_cup_container: {
    label: "Plastic Cup / Container",
    short: "Cup",
    color: "#c084fc",
    lightColor: "#7e22ce",
  },
  // Pretrained COCO preview classes (shown until TACO best.pt is uploaded)
  bottle: {
    label: "Bottle",
    short: "Bottle",
    color: "#34d399",
    lightColor: "#047857",
  },
  cup: {
    label: "Cup",
    short: "Cup",
    color: "#c084fc",
    lightColor: "#7e22ce",
  },
  "wine glass": {
    label: "Glassware",
    short: "Glass",
    color: "#22d3ee",
    lightColor: "#0e7490",
  },
  bowl: {
    label: "Container / Bowl",
    short: "Bowl",
    color: "#fbbf24",
    lightColor: "#a16207",
  },
  book: {
    label: "Paper / Box",
    short: "Paper",
    color: "#fb923c",
    lightColor: "#c2410c",
  },
  handbag: {
    label: "Bag",
    short: "Bag",
    color: "#f472b6",
    lightColor: "#be185d",
  },
  backpack: {
    label: "Bag / Pack",
    short: "Pack",
    color: "#a3e635",
    lightColor: "#4d7c0f",
  },
};

export function getClassMeta(className: string) {
  return (
    CLASS_META[className] ?? {
      label: className.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      short: className.replace(/_/g, " "),
      color: "#34d399",
      lightColor: "#047857",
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
  bbox: [number, number, number, number];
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
  source: "upload" | "camera" | "sample";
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
