const ACCEPTED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
]);

export const MAX_UPLOAD_MB = 10;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const MAX_SEND_DIMENSION = 1280;

export interface PreparedImage {
  blob: Blob;
  previewUrl: string;
  filename: string;
  width: number;
  height: number;
}

export function validateImageFile(file: File): string | null {
  if (file.type && !ACCEPTED_MIME_TYPES.has(file.type.toLowerCase())) {
    return "Unsupported image format. Please choose a JPG, PNG, or WEBP image.";
  }
  if (file.size === 0) {
    return "The selected file is empty.";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File exceeds the ${MAX_UPLOAD_MB} MB size limit.`;
  }
  return null;
}

function loadHtmlImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(new Error("Could not decode image. Try another valid JPG, PNG, or WEBP file."));
    img.src = url;
  });
}

/**
 * Loads an uploaded image, downscales large photos to <= 1280px for fast upload
 * and lower backend latency, and returns a clean JPEG blob + preview URL.
 */
export async function prepareImageForDetection(file: File): Promise<PreparedImage> {
  const err = validateImageFile(file);
  if (err) {
    throw new Error(err);
  }

  const tempUrl = URL.createObjectURL(file);
  try {
    const img = await loadHtmlImage(tempUrl);
    const scale = Math.min(1, MAX_SEND_DIMENSION / Math.max(img.naturalWidth, img.naturalHeight));
    const targetW = Math.max(1, Math.round(img.naturalWidth * scale));
    const targetH = Math.max(1, Math.round(img.naturalHeight * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Unable to initialize image canvas.");
    }
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error("Failed to encode image."))),
        "image/jpeg",
        0.92
      );
    });

    const previewUrl = URL.createObjectURL(blob);
    return {
      blob,
      previewUrl,
      filename: file.name || "upload.jpg",
      width: targetW,
      height: targetH,
    };
  } finally {
    URL.revokeObjectURL(tempUrl);
  }
}
