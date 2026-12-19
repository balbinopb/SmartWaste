#!/usr/bin/env python3
"""Evaluate and compare SmartWaste models on held-out TACO test splits and documentary sample scenes.

Usage:
  .venv/bin/python training/evaluate.py --weights models/best.pt --imgsz 640 --tag baseline_yolov8n
  .venv/bin/python training/evaluate.py --weights training/runs/yolov8m_800_stage2_taco/weights/best.pt --imgsz 800 --tag v2_yolov8m_stage2
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import certifi
import torch

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "training" / "data"
SAMPLES_DIR = ROOT / "frontend" / "public" / "samples"
EVAL_OUT_DIR = ROOT / "training" / "runs" / "eval_reports"

CLASS_NAMES = [
    "plastic_bottle",
    "plastic_bag_wrapper",
    "can",
    "paper_carton",
    "glass",
    "plastic_cup_container",
]


def eval_split(
    model: YOLO,
    yaml_path: Path,
    split: str,
    imgsz: int,
    device: str,
    agnostic_nms: bool,
    project_dir: Path,
    run_name: str,
) -> dict:
    metrics = model.val(
        data=str(yaml_path),
        split=split,
        imgsz=imgsz,
        device=device,
        agnostic_nms=agnostic_nms,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        verbose=False,
        plots=True,
    )
    box = metrics.box
    per_class = {}
    ap50_arr = list(box.ap50) if getattr(box, "ap50", None) is not None else []
    ap_arr = list(box.ap) if getattr(box, "ap", None) is not None else []
    ap_idx = list(box.ap_class_index) if getattr(box, "ap_class_index", None) is not None else []
    for pos, cls_id in enumerate(ap_idx):
        cname = CLASS_NAMES[int(cls_id)] if 0 <= int(cls_id) < len(CLASS_NAMES) else str(cls_id)
        per_class[cname] = {
            "ap50": round(float(ap50_arr[pos]), 4) if pos < len(ap50_arr) else None,
            "ap50_95": round(float(ap_arr[pos]), 4) if pos < len(ap_arr) else None,
        }
    p = float(box.mp)
    r = float(box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class": per_class,
    }


def eval_samples(model: YOLO, imgsz: int, agnostic_nms: bool) -> dict:
    """Run CPU inference on the 4 documentary sample scenes and record boxes & CPU latency."""
    out = {}
    sample_paths = sorted(SAMPLES_DIR.glob("*.jpg"))
    # Warmup once on CPU
    if sample_paths:
        model.predict(source=str(sample_paths[0]), imgsz=imgsz, conf=0.05, iou=0.45, agnostic_nms=agnostic_nms, device="cpu", verbose=False)

    for sp in sample_paths:
        times = []
        res = None
        for _ in range(3):
            t0 = time.perf_counter()
            res = model.predict(
                source=str(sp),
                imgsz=imgsz,
                conf=0.05,
                iou=0.45,
                agnostic_nms=agnostic_nms,
                device="cpu",
                verbose=False,
            )[0]
            times.append((time.perf_counter() - t0) * 1000.0)
        dets = []
        if res is not None and res.boxes is not None:
            for b in res.boxes:
                cid = int(b.cls.item())
                dets.append(
                    {
                        "class_name": str(res.names[cid]),
                        "confidence": round(float(b.conf.item()), 4),
                        "bbox": [round(float(v), 1) for v in b.xyxy[0].tolist()],
                    }
                )
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        out[sp.stem] = {
            "cpu_ms_mean": round(sum(times) / len(times), 2),
            "dets_at_025": [d for d in dets if d["confidence"] >= 0.25],
            "dets_at_005": dets,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SmartWaste model across TACO & sample benchmarks.")
    parser.add_argument("--weights", required=True, help="Path to .pt model weights.")
    parser.add_argument("--imgsz", type=int, default=800, help="Evaluation image size.")
    parser.add_argument("--tag", required=True, help="Short label for saved JSON report.")
    parser.add_argument("--device", default="auto", help="auto | mps | 0 | cpu")
    parser.add_argument("--no-agnostic-nms", action="store_true", help="Disable class-agnostic NMS.")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    wpath = Path(args.weights)
    if not wpath.is_file():
        raise SystemExit(f"Weights not found: {wpath}")

    agnostic = not args.no_agnostic_nms
    model = YOLO(str(wpath))
    n_params = sum(p.numel() for p in model.model.parameters())

    report = {
        "tag": args.tag,
        "weights": str(wpath),
        "file_mb": round(wpath.stat().st_size / (1024 * 1024), 2),
        "params": n_params,
        "imgsz": args.imgsz,
        "agnostic_nms": agnostic,
        "benchmarks": {},
    }

    suites = [
        ("taco_val_clean", DATA_ROOT / "taco_eval_clean" / "taco_eval_clean.yaml", "val"),
        ("taco_test_clean", DATA_ROOT / "taco_eval_clean" / "taco_eval_clean.yaml", "test"),
        ("taco_test_strict", DATA_ROOT / "taco_eval_strict" / "taco_eval_strict.yaml", "test"),
        ("merged_val", DATA_ROOT / "smartwaste_v2" / "smartwaste_v2.yaml", "val"),
    ]
    for sname, ypath, split in suites:
        if not ypath.is_file():
            continue
        print(f"Evaluating [{args.tag}] on {sname} (imgsz={args.imgsz}, agnostic_nms={agnostic})...")
        report["benchmarks"][sname] = eval_split(
            model,
            ypath,
            split,
            args.imgsz,
            device,
            agnostic,
            EVAL_OUT_DIR / "plots",
            f"{args.tag}_{sname}",
        )

    print(f"Benchmarking [{args.tag}] on 4 documentary sample scenes (CPU)...")
    report["samples"] = eval_samples(model, args.imgsz, agnostic)

    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = EVAL_OUT_DIR / f"{args.tag}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Summary for {args.tag} ({report['file_mb']} MB, {n_params:,} params) ===")
    for sname, res in report["benchmarks"].items():
        print(
            f"  {sname:18s} | mAP@50={res['mAP50']*100:5.2f}% | mAP@50-95={res['mAP50_95']*100:5.2f}% "
            f"| P={res['precision']*100:5.2f}% | R={res['recall']*100:5.2f}% | F1={res['f1']*100:5.2f}%"
        )
        for cname, cm in res["per_class"].items():
            print(f"      {cname:24s}: AP@50={cm['ap50']*100:5.2f}%  AP@50-95={cm['ap50_95']*100:5.2f}%")
    print(f"\nSaved full evaluation report -> {out_file}")


if __name__ == "__main__":
    main()
