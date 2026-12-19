"""FastAPI entrypoint for the SmartWaste AI inference backend."""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from io import BytesIO
import time

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    INPUT_SIZE,
    MAX_CONCURRENT_INFERENCES,
    MAX_FILE_BYTES,
    MAX_FILE_MB,
    RATE_LIMIT_PER_MIN,
    get_allowed_origins,
)
from .detector import detector
from .schemas import DetectResponse, HealthResponse, ImageDimensions

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",  # Allow generic binary uploads; Pillow validates magic bytes
}

inference_semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_RATE_WINDOW_SECONDS = 60.0


def _check_rate_limit(request: Request) -> None:
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    bucket = _rate_buckets[client_ip]
    while bucket and (now - bucket[0]) > _RATE_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        retry_after = max(1, int(_RATE_WINDOW_SECONDS - (now - bucket[0])))
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_PER_MIN} requests/minute). Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
    bucket.append(now)
    # Prevent unbounded memory growth from stale IPs
    if len(_rate_buckets) > 2000:
        stale = [ip for ip, q in _rate_buckets.items() if not q or (now - q[-1]) > _RATE_WINDOW_SECONDS]
        for ip in stale:
            del _rate_buckets[ip]


@asynccontextmanager
async def lifespan(_: FastAPI):
    detector.load()
    yield


app = FastAPI(
    title="SmartWaste AI API",
    version="1.0.0",
    description="YOLOv8n waste detection API for SmartWaste AI (TACO 6-class model).",
    lifespan=lifespan,
)

origins = get_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials="*" not in origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api")
def api_info() -> dict[str, str]:
    return {
        "service": "SmartWaste AI API",
        "health": "/health",
        "docs": "/docs",
        "detect": "/api/v1/detect",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if detector.is_loaded else "degraded",
        model_loaded=detector.is_loaded,
        model=detector.model_name,
        runtime=detector.runtime,
        input_size=detector.input_size,
        classes=detector.class_names,
        message=detector.status_message,
    )


@app.post("/api/v1/detect", response_model=DetectResponse)
async def detect_waste(
    request: Request,
    file: UploadFile = File(...),
    conf_min: float = Form(0.05),
    iou: float = Form(0.45),
) -> DetectResponse:
    _check_rate_limit(request)

    if not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=detector.status_message
            or "Model checkpoint is missing. Place best.onnx or best.pt in backend/models/.",
        )

    if not (0.01 <= conf_min <= 0.95):
        raise HTTPException(status_code=400, detail="conf_min must be between 0.01 and 0.95.")
    if not (0.10 <= iou <= 0.95):
        raise HTTPException(status_code=400, detail="iou must be between 0.10 and 0.95.")

    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type `{content_type}`. Upload a JPG, PNG, or WEBP image.",
        )

    raw = await file.read(MAX_FILE_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size is {MAX_FILE_MB} MB.",
        )

    try:
        with Image.open(BytesIO(raw)) as opened:
            opened.verify()
        with Image.open(BytesIO(raw)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Please upload a valid JPG, PNG, or WEBP image.",
        ) from exc

    width, height = image.size

    async with inference_semaphore:
        try:
            detections, inference_ms = await asyncio.to_thread(
                detector.predict, image, conf_min, iou
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return DetectResponse(
        image=ImageDimensions(width=width, height=height),
        inference_ms=inference_ms,
        model=detector.model_name,
        runtime=detector.runtime or "unknown",
        detections=detections,
    )
