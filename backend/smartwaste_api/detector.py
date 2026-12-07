"""YOLOv8 waste detector supporting ONNX Runtime (preferred) and Ultralytics (.pt)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import (
    ALLOW_PRETRAINED_FALLBACK,
    CLASS_NAMES,
    INPUT_SIZE,
    MODEL_DISPLAY_NAME,
    get_model_path,
)

logger = logging.getLogger("smartwaste.detector")

# Waste/container-relevant COCO classes used only while running pretrained yolov8n.pt preview
PREVIEW_WASTE_COCO_CLASSES: set[str] = {
    "bottle",
    "cup",
    "wine glass",
    "bowl",
    "fork",
    "knife",
    "spoon",
    "book",
    "handbag",
    "backpack",
    "banana",
    "apple",
    "orange",
}


def _letterbox(image: Image.Image, target_size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved and pad to (target_size, target_size)."""
    orig_w, orig_h = image.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2

    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    canvas.paste(resized, (pad_left, pad_top))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    tensor = np.expand_dims(chw, axis=0)
    return tensor, scale, pad_left, pad_top


def _nms_single_class(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy Non-Maximum Suppression for a single class."""
    order = scores.argsort()[::-1]
    keep: list[int] = []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)

        order = rest[iou <= iou_thresh]

    return keep


class SmartWasteDetector:
    """Singleton wrapper that loads best.onnx or best.pt and degrades gracefully if absent."""

    def __init__(self) -> None:
        self.model_path: Path | None = None
        self.runtime: str | None = None
        self.session: Any = None
        self.input_name: str | None = None
        self.yolo_model: Any = None
        self.class_names: list[str] = list(CLASS_NAMES)
        self.status_message: str | None = None
        self.is_pretrained_fallback: bool = False

    @property
    def is_loaded(self) -> bool:
        return self.session is not None or self.yolo_model is not None

    @property
    def model_name(self) -> str:
        return "yolov8n-coco-preview" if self.is_pretrained_fallback else MODEL_DISPLAY_NAME

    def load(self) -> None:
        """Load the configured model checkpoint, or fall back to pretrained yolov8n.pt for live preview."""
        path = get_model_path()
        self.model_path = path
        self.session = None
        self.yolo_model = None
        self.runtime = None
        self.is_pretrained_fallback = False

        if path is None:
            if ALLOW_PRETRAINED_FALLBACK:
                try:
                    from ultralytics import YOLO

                    self.yolo_model = YOLO("yolov8n.pt")
                    if isinstance(self.yolo_model.names, dict) and self.yolo_model.names:
                        self.class_names = [
                            str(self.yolo_model.names[idx])
                            for idx in sorted(self.yolo_model.names.keys())
                        ]
                    self.runtime = "ultralytics-preview"
                    self.is_pretrained_fallback = True
                    self.status_message = (
                        "Running pretrained YOLOv8n (COCO preview) because custom TACO "
                        "`best.onnx`/`best.pt` is not uploaded yet. Upload your trained "
                        "checkpoint to `models/` to switch automatically to the 6-class waste model."
                    )
                    logger.info(self.status_message)
                    return
                except Exception as exc:
                    logger.exception("Pretrained fallback load failed: %s", exc)

            self.status_message = (
                "Model checkpoint not found. Place trained `best.onnx` or `best.pt` "
                "inside `backend/models/` and restart the server to enable detection."
            )
            logger.warning(self.status_message)
            return

        suffix = path.suffix.lower()
        try:
            if suffix == ".onnx":
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(
                    str(path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self.input_name = self.session.get_inputs()[0].name
                self.runtime = "onnxruntime"
                self.status_message = None
                logger.info("Loaded ONNX model from %s", path)
            elif suffix == ".pt":
                from ultralytics import YOLO

                self.yolo_model = YOLO(str(path))
                if isinstance(self.yolo_model.names, dict) and self.yolo_model.names:
                    self.class_names = [
                        str(self.yolo_model.names[idx])
                        for idx in sorted(self.yolo_model.names.keys())
                    ]
                self.runtime = "ultralytics"
                self.status_message = None
                logger.info("Loaded Ultralytics model from %s", path)
            else:
                self.status_message = (
                    f"Unsupported model file extension `{suffix}` at `{path}`. "
                    "Use `.onnx` or `.pt`."
                )
                logger.error(self.status_message)
        except Exception as exc:
            self.status_message = f"Failed to load model checkpoint `{path.name}`: {exc}"
            logger.exception("Error loading checkpoint %s", path)

    def predict(
        self,
        image: Image.Image,
        conf_min: float = 0.05,
        iou: float = 0.45,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run inference on an RGB PIL image and return (detections, inference_ms)."""
        if not self.is_loaded:
            raise RuntimeError(self.status_message or "Model checkpoint is not loaded.")

        t0 = time.perf_counter()
        if self.runtime == "onnxruntime":
            detections = self._predict_onnx(image, conf_min=conf_min, iou=iou)
        else:
            detections = self._predict_ultralytics(image, conf_min=conf_min, iou=iou)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return detections, inference_ms

    def _predict_onnx(
        self,
        image: Image.Image,
        conf_min: float,
        iou: float,
    ) -> list[dict[str, Any]]:
        orig_w, orig_h = image.size
        tensor, scale, pad_left, pad_top = _letterbox(image, INPUT_SIZE)
        raw_outputs = self.session.run(None, {self.input_name: tensor})
        preds = np.squeeze(raw_outputs[0], axis=0)

        # Standard YOLOv8 ONNX output is (4 + num_classes, 8400); transpose to (8400, 4 + num_classes)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.size == 0 or preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= conf_min
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        cx, cy, bw, bh = (
            boxes_xywh[:, 0],
            boxes_xywh[:, 1],
            boxes_xywh[:, 2],
            boxes_xywh[:, 3],
        )
        x1 = np.clip((cx - bw / 2.0 - pad_left) / scale, 0.0, float(orig_w))
        y1 = np.clip((cy - bh / 2.0 - pad_top) / scale, 0.0, float(orig_h))
        x2 = np.clip((cx + bw / 2.0 - pad_left) / scale, 0.0, float(orig_w))
        y2 = np.clip((cy + bh / 2.0 - pad_top) / scale, 0.0, float(orig_h))
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        raw_results: list[dict[str, Any]] = []
        for cls_id in np.unique(class_ids):
            cls_mask = class_ids == cls_id
            cls_boxes = boxes_xyxy[cls_mask]
            cls_scores = confidences[cls_mask]
            kept = _nms_single_class(cls_boxes, cls_scores, iou_thresh=iou)
            label = (
                self.class_names[int(cls_id)]
                if 0 <= int(cls_id) < len(self.class_names)
                else str(int(cls_id))
            )
            for idx in kept:
                b = cls_boxes[idx]
                raw_results.append(
                    {
                        "class_id": int(cls_id),
                        "class_name": label,
                        "confidence": round(float(cls_scores[idx]), 4),
                        "bbox": [round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1), round(float(b[3]), 1)],
                    }
                )

        raw_results.sort(key=lambda item: item["confidence"], reverse=True)
        for idx, item in enumerate(raw_results):
            item["id"] = idx
        return raw_results

    def _predict_ultralytics(
        self,
        image: Image.Image,
        conf_min: float,
        iou: float,
    ) -> list[dict[str, Any]]:
        result = self.yolo_model.predict(
            source=image,
            conf=conf_min,
            iou=iou,
            imgsz=INPUT_SIZE,
            device="cpu",
            verbose=False,
        )[0]
        names = result.names
        raw_results: list[dict[str, Any]] = []

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                label = (
                    str(names.get(cls_id, cls_id))
                    if isinstance(names, dict)
                    else str(names[cls_id])
                )
                if self.is_pretrained_fallback and label not in PREVIEW_WASTE_COCO_CLASSES:
                    continue
                xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                raw_results.append(
                    {
                        "class_id": cls_id,
                        "class_name": label,
                        "confidence": round(float(box.conf.item()), 4),
                        "bbox": xyxy,
                    }
                )

        raw_results.sort(key=lambda item: item["confidence"], reverse=True)
        for idx, item in enumerate(raw_results):
            item["id"] = idx
        return raw_results


detector = SmartWasteDetector()
