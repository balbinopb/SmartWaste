#!/usr/bin/env python3
"""Render side-by-side Before (old YOLOv8n) vs After (new YOLO11s @ 800px + agnostic NMS) comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [
    ("canteen_table.jpg", "Cafeteria Table"),
    ("park_mixed.jpg", "Park Walkway"),
    ("campus_bottles.jpg", "Campus Bench"),
    ("street_glass.jpg", "Street Curb"),
]
COLORS = {
    "plastic_bottle": (37, 99, 235),
    "plastic_bag_wrapper": (217, 119, 6),
    "can": (220, 38, 38),
    "paper_carton": (22, 163, 74),
    "glass": (6, 182, 212),
    "plastic_cup_container": (147, 51, 234),
}


def draw_preds(img_path: Path, model: YOLO, imgsz: int, agnostic: bool, title: str, conf: float = 0.25) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    res = model.predict(
        source=im,
        imgsz=imgsz,
        conf=conf,
        iou=0.45,
        agnostic_nms=agnostic,
        device="cpu",
        verbose=False,
    )[0]
    w, h = im.size
    scale = 680 / max(w, h)
    im_s = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im_s)
    n_boxes = 0
    if res.boxes is not None:
        for b in res.boxes:
            c = float(b.conf.item())
            cid = int(b.cls.item())
            cname = str(res.names[cid])
            x1, y1, x2, y2 = [v * scale for v in b.xyxy[0].tolist()]
            col = COLORS.get(cname, (255, 255, 255))
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            lbl = f"{cname} {c*100:.0f}%"
            tw = len(lbl) * 6 + 8
            ty = max(0, y1 - 16)
            draw.rectangle([x1, ty, x1 + tw, ty + 16], fill=col)
            draw.text((x1 + 4, ty + 2), lbl, fill=(255, 255, 255))
            n_boxes += 1
    draw.rectangle([0, 0, im_s.width, 24], fill=(15, 23, 42))
    draw.text((8, 5), f"{title} — {n_boxes} dets @ conf>=0.25", fill=(255, 255, 255))
    return im_s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="models/best.pt")
    parser.add_argument("--new", required=True)
    parser.add_argument("--out", default="training/runs/eval_reports/before_vs_after_samples.jpg")
    args = parser.parse_args()

    old_m = YOLO(str(ROOT / args.old))
    new_m = YOLO(str(ROOT / args.new))

    rows = []
    for fname, label in SAMPLES:
        p = ROOT / "frontend" / "public" / "samples" / fname
        left = draw_preds(p, old_m, 640, False, f"BEFORE (YOLOv8n 640): {label}")
        right = draw_preds(p, new_m, 800, True, f"AFTER (YOLO11s 800 + agNMS): {label}")
        row = Image.new("RGB", (left.width + right.width + 12, max(left.height, right.height)), (24, 24, 27))
        row.paste(left, (0, 0))
        row.paste(right, (left.width + 12, 0))
        rows.append(row)

    total_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + 12 * (len(rows) - 1)
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 27))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height + 12

    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, quality=90)
    print(f"Saved visual comparison -> {out_p}")


if __name__ == "__main__":
    main()
