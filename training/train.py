#!/usr/bin/env python3
"""Two-stage YOLOv8m @ 800px training pipeline for SmartWaste AI v2 (Apple MPS / CUDA).

Stage 1: Multi-dataset generalization (TACO + Bangladesh + RealDirt + clean non-Plastic GreenSnap)
Stage 2: Domain-focused low-LR fine-tuning anchored on TACO + outdoor litter (validated on pure TACO val)

Usage:
  .venv/bin/python training/train.py
  .venv/bin/python training/train.py --stage1-epochs 45 --stage2-epochs 20 --batch 8 --imgsz 800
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
# Allow MPS fallback for any unsupported op without crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "training" / "data" / "smartwaste_v2"
RUNS_DIR = ROOT / "training" / "runs"


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_stage(
    *,
    name: str,
    weights: str | Path,
    data_yaml: Path,
    device: str,
    epochs: int,
    imgsz: int,
    batch: int,
    lr0: float,
    lrf: float,
    warmup_epochs: float,
    patience: int,
    mosaic: float,
    close_mosaic: int,
    mixup: float,
    copy_paste: float,
    scale: float,
    degrees: float,
    erasing: float,
    amp: bool,
    workers: int,
) -> Path:
    print(f"\n{'=' * 72}")
    print(f"Starting {name}: weights={weights} | data={data_yaml.name} | device={device}")
    print(f"  epochs={epochs}, imgsz={imgsz}, batch={batch}, lr0={lr0}, cos_lr=True, amp={amp}")
    print(f"{'=' * 72}\n")

    t0 = time.perf_counter()
    model = YOLO(str(weights))
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        nbs=64,
        device=device,
        workers=workers,
        project=str(RUNS_DIR),
        name=name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=lr0,
        lrf=lrf,
        cos_lr=True,
        warmup_epochs=warmup_epochs,
        weight_decay=0.0005,
        patience=patience,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        scale=scale,
        translate=0.1,
        degrees=degrees,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        erasing=erasing,
        amp=amp,
        seed=42,
        deterministic=False,  # deterministic=True triggers unsupported ops on MPS
        plots=True,
        val=True,
        save=True,
        verbose=True,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0
    best_pt = RUNS_DIR / name / "weights" / "best.pt"
    print(f"\n[{name}] Finished in {elapsed_min:.1f} min -> {best_pt}")
    if hasattr(results, "results_dict"):
        print(f"[{name}] Best metrics: {json.dumps(results.results_dict, indent=2)}")
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmartWaste AI v2 detector @ 800px.")
    parser.add_argument("--model", default="training/yolo11s.pt", help="Base Ultralytics model weights.")
    parser.add_argument("--imgsz", type=int, default=800, help="Training & validation resolution.")
    parser.add_argument("--batch", type=int, default=8, help="Mini-batch size (gradient-accumulated to nbs=64).")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--device", default="auto", help="auto | mps | 0 | cpu")
    parser.add_argument("--run-prefix", default="yolo11s_800", help="Prefix for training/runs/<prefix>_stage* folders.")
    parser.add_argument("--curated", action="store_true", help="Use balanced ~3,500-image curated manifests for fast M4 MPS training.")
    parser.add_argument("--stage1-epochs", type=int, default=22, help="Stage 1 multi-dataset epochs.")
    parser.add_argument("--stage2-epochs", type=int, default=10, help="Stage 2 TACO/outdoor fine-tune epochs.")
    parser.add_argument("--skip-stage1", action="store_true", help="Resume directly into Stage 2 from existing Stage 1 best.pt.")
    parser.add_argument("--skip-stage2", action="store_true", help="Run Stage 1 only.")
    parser.add_argument("--amp", action="store_true", help="Enable AMP (disabled by default on MPS for FP32 stability).")
    args = parser.parse_args()

    device = select_device(args.device)
    use_amp = args.amp or (device != "mps" and device != "cpu")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    stage1_yaml = DATA_DIR / ("smartwaste_v2_curated.yaml" if args.curated else "smartwaste_v2.yaml")
    stage2_yaml = DATA_DIR / ("smartwaste_stage2_curated.yaml" if args.curated else "smartwaste_stage2_taco.yaml")
    if not stage1_yaml.is_file():
        raise SystemExit(f"Dataset YAML not found at {stage1_yaml}. Run training/prepare_dataset.py first.")

    s1_name = f"{args.run_prefix}_stage1_multi"
    s2_name = f"{args.run_prefix}_stage2_taco"
    stage1_best = RUNS_DIR / s1_name / "weights" / "best.pt"
    if not args.skip_stage1:
        stage1_best = run_stage(
            name=s1_name,
            weights=args.model,
            data_yaml=stage1_yaml,
            device=device,
            epochs=args.stage1_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            lr0=0.001,
            lrf=0.01,
            warmup_epochs=3.0,
            patience=10,
            mosaic=1.0,
            close_mosaic=min(6, max(2, args.stage1_epochs // 4)),
            mixup=0.15,
            copy_paste=0.0,
            scale=0.6,
            degrees=5.0,
            erasing=0.2,
            amp=use_amp,
            workers=args.workers,
        )

    if not args.skip_stage2:
        if not stage1_best.is_file():
            raise SystemExit(f"Stage 1 checkpoint missing at {stage1_best}.")
        run_stage(
            name=s2_name,
            weights=stage1_best,
            data_yaml=stage2_yaml,
            device=device,
            epochs=args.stage2_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            lr0=0.00025,
            lrf=0.05,
            warmup_epochs=2.0,
            patience=6,
            mosaic=0.8,
            close_mosaic=min(4, max(2, args.stage2_epochs // 3)),
            mixup=0.10,
            copy_paste=0.0,
            scale=0.5,
            degrees=3.0,
            erasing=0.1,
            amp=use_amp,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
