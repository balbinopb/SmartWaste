import type { DetectResponse, HealthResponse } from "./types";

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured) {
    return configured.replace(/\/+$/, "");
  }
  return "https://dafatsq-smartwaste-api.hf.space";
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (typeof data?.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
  } catch {
    // Ignore JSON parse errors on non-JSON error responses
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const baseUrl = getApiBaseUrl();
  const res = await fetch(`${baseUrl}/health`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    throw new ApiError(await parseErrorDetail(res), res.status);
  }
  return (await res.json()) as HealthResponse;
}

export async function detectWaste(
  file: Blob,
  filename: string,
  options?: { confMin?: number; iou?: number; signal?: AbortSignal }
): Promise<DetectResponse> {
  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  formData.append("file", file, filename);
  formData.append("conf_min", String(options?.confMin ?? 0.05));
  formData.append("iou", String(options?.iou ?? 0.45));

  const res = await fetch(`${baseUrl}/api/v1/detect`, {
    method: "POST",
    body: formData,
    signal: options?.signal,
  });

  if (!res.ok) {
    throw new ApiError(await parseErrorDetail(res), res.status);
  }

  return (await res.json()) as DetectResponse;
}
