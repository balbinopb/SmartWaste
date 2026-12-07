"""Pydantic schemas for SmartWaste AI API responses."""
from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    model: str
    runtime: str | None = None
    input_size: int
    classes: list[str]
    message: str | None = None


class ImageDimensions(BaseModel):
    width: int
    height: int


class DetectionItem(BaseModel):
    id: int
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2] in original image pixels")


class DetectResponse(BaseModel):
    image: ImageDimensions
    inference_ms: float
    model: str
    runtime: str
    detections: list[DetectionItem]
