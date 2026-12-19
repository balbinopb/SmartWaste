#!/usr/bin/env python3
"""Build a clean, zero-conflict, multi-dataset YOLO corpus for SmartWaste AI v2.

All 5 sources download as compact single ZIP/Parquet archives from Hugging Face Hub
(no API keys, no slow 15,000-file Xet fetches, resumable downloads):

  1. Zesky665/TACO (COCO_format.zip — full 1,500-image TACO dataset, MIT)
     - 60 fine-grained litter categories -> all 6 SmartWaste classes.
     - Strictly stratified 75/15/10 image-level split (seed=42).
     - Pure TACO val & test splits are preserved untouched for apples-to-apples
       benchmarking against the original YOLOv8n baseline.
  2. berkimren/bangladesh-recyclable-waste-yolo (Bangladesh_EVREN_YOLO.zip, 223 MB, CC BY 4.0)
     - Real-world outdoor South/Southeast Asian litter.
     - Maps Paper -> paper_carton, Plastic Bottle -> plastic_bottle, Plastic bag -> plastic_bag_wrapper.
     - Zero-conflict rule: skips images containing generic "Plastic waste".
  3. berkimren/realdirt-waste-yolo (RealDirt_EVREN_YOLO.zip, 248 MB, CC BY 4.0)
     - Clean 3-class mapping: plast_bot -> plastic_bottle, plast_bag -> plastic_bag_wrapper,
       carton -> paper_carton.
  4. dmedhi/garbage-image-classification-detection (140 MB Parquet, 640x640, CC BY 4.0)
     - Zero-conflict rule: uses ONLY Glass, Metal, Cardboard, Paper (skips Plastic/Garbage/Trash).
  5. keremberke/garbage-object-detection (176 MB ZIPs, CC BY 4.0)
     - Zero-conflict rule: skips any image containing Plastic or Biodegradable; supplements
       can (metal), glass, and paper_carton with balanced caps prioritizing in-context boxes.

Usage:
  .venv/bin/python -u training/prepare_dataset.py --clean-cache
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import random
import shutil
import time
import zipfile

import certifi
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageOps
import pyarrow.parquet as pq
import requests

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "training" / "data"
CACHE_DIR = DATA_ROOT / "cache"
OUT_DIR = DATA_ROOT / "smartwaste_v2"
TACO_CLEAN_DIR = DATA_ROOT / "taco_eval_clean"
TACO_STRICT_DIR = DATA_ROOT / "taco_eval_strict"

CLASS_NAMES = [
    "plastic_bottle",        # 0
    "plastic_bag_wrapper",   # 1
    "can",                   # 2
    "paper_carton",          # 3
    "glass",                 # 4
    "plastic_cup_container", # 5
]

# Clean TACO mapping: excludes nested/detached micro bottle caps (55% overlap inside bottles)
# and tiny pop tabs so training focuses on whole recyclable waste objects.
TACO_CLEAN_MAP: dict[str, int] = {
    # 0: plastic_bottle
    "Clear plastic bottle": 0,
    "Other plastic bottle": 0,
    # 1: plastic_bag_wrapper
    "Plastic film": 1,
    "Other plastic wrapper": 1,
    "Single-use carrier bag": 1,
    "Crisp packet": 1,
    "Garbage bag": 1,
    "Polypropylene bag": 1,
    # 2: can
    "Drink can": 2,
    "Food Can": 2,
    "Aerosol": 2,
    # 3: paper_carton
    "Other carton": 3,
    "Normal paper": 3,
    "Paper cup": 3,
    "Corrugated carton": 3,
    "Drink carton": 3,
    "Meal carton": 3,
    "Paper bag": 3,
    "Tissues": 3,
    "Wrapping paper": 3,
    "Magazine paper": 3,
    "Egg carton": 3,
    "Toilet tube": 3,
    "Pizza box": 3,
    # 4: glass
    "Glass bottle": 4,
    "Glass jar": 4,
    "Glass cup": 4,
    "Broken glass": 4,
    # 5: plastic_cup_container
    "Disposable plastic cup": 5,
    "Other plastic cup": 5,
    "Foam cup": 5,
    "Plastic lid": 5,
    "Disposable food container": 5,
    "Foam food container": 5,
    "Spread tub": 5,
    "Other plastic container": 5,
    "Tupperware": 5,
}

# Strict TACO mapping (matching plan/01_dataset_and_model.md including caps & pop tabs)
TACO_STRICT_MAP: dict[str, int] = {
    **TACO_CLEAN_MAP,
    "Plastic bottle cap": 0,
    "Pop tab": 2,
}

BANGLADESH_MAP: dict[int, int] = {0: 3, 1: 0, 2: 1}  # Paper, Plastic Bottle, Plastic bag
BANGLADESH_FORBIDDEN = {3}                           # Generic Plastic waste

REALDIRT_MAP: dict[int, int] = {0: 0, 1: 1, 2: 3}    # plast_bot, plast_bag, carton

DMEDHI_MAP: dict[str, int] = {
    "Glass": 4,
    "Metal": 2,
    "Cardboard": 3,
    "Paper": 3,
}

KEREMBERKE_MAP: dict[str, int] = {
    "glass": 4,
    "metal": 2,
    "cardboard": 3,
    "paper": 3,
}
KEREMBERKE_FORBIDDEN = {"plastic", "biodegradable"}

MAX_IMAGE_SIDE = 1280
SEED = 42


def save_pil_resized(im: Image.Image, dst: Path, max_side: int = MAX_IMAGE_SIDE, apply_exif: bool = True) -> tuple[int, int]:
    if apply_exif:
        im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    orig_w, orig_h = im.size
    scale = min(1.0, max_side / max(orig_w, orig_h))
    if scale < 1.0:
        im = im.resize(
            (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
            Image.Resampling.LANCZOS,
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, format="JPEG", quality=92, optimize=True)
    return orig_w, orig_h


def save_resized_file(src: Path, dst: Path, max_side: int = MAX_IMAGE_SIDE, apply_exif: bool = True) -> tuple[int, int]:
    with Image.open(src) as im:
        return save_pil_resized(im, dst, max_side=max_side, apply_exif=apply_exif)


def clamp_yolo_box(xc: float, yc: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(1.0, xc - w / 2.0))
    y1 = max(0.0, min(1.0, yc - h / 2.0))
    x2 = max(0.0, min(1.0, xc + w / 2.0))
    y2 = max(0.0, min(1.0, yc + h / 2.0))
    nw = x2 - x1
    nh = y2 - y1
    if nw < 0.004 or nh < 0.004 or (nw * nh) < 2.5e-5:
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh)


def coco_xywh_to_yolo(bbox: list[float], img_w: float, img_h: float) -> tuple[float, float, float, float] | None:
    if len(bbox) < 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, bw, bh = map(float, bbox[:4])
    return clamp_yolo_box((x + bw / 2.0) / img_w, (y + bh / 2.0) / img_h, bw / img_w, bh / img_h)


def write_yolo_labels(path: Path, labels: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls, xc, yc, w, h in labels]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def parse_yolo_txt(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse both 5-column YOLO bbox lines and multi-point YOLO polygon lines into (cls, xc, yc, w, h)."""
    out: list[tuple[int, float, float, float, float]] = []
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(vals) == 4:
            xc, yc, w, h = vals
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            # YOLO segmentation polygon (x1 y1 x2 y2 ...) -> tight enclosing bounding box
            xs = vals[0::2]
            ys = vals[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            xc, yc, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
        else:
            continue
        out.append((cls, xc, yc, w, h))
    return out


def prepare_bangladesh(rng: random.Random, clean_cache: bool) -> Counter:
    print("\n[1/5] Downloading berkimren/bangladesh-recyclable-waste-yolo (223 MB)...")
    zip_dir = CACHE_DIR / "bangladesh"
    zip_path = Path(
        hf_hub_download(
            repo_id="berkimren/bangladesh-recyclable-waste-yolo",
            filename="Bangladesh_EVREN_YOLO.zip",
            repo_type="dataset",
            local_dir=str(zip_dir),
        )
    )
    extract_dir = zip_dir / "extracted"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    base = extract_dir
    for cand in extract_dir.rglob("train"):
        if (cand / "images").is_dir():
            base = cand.parent
            break

    stats = Counter()
    for src_split, dst_split in (("train", "train"), ("val", "val")):
        img_dir = base / src_split / "images"
        lbl_dir = base / src_split / "labels"
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            raw_labels = parse_yolo_txt(lbl_dir / f"{img_path.stem}.txt")
            if not raw_labels:
                continue
            if any(c in BANGLADESH_FORBIDDEN for c, *_ in raw_labels):
                stats["skipped_conflict"] += 1
                continue
            mapped = []
            for c, xc, yc, w, h in raw_labels:
                if c not in BANGLADESH_MAP:
                    continue
                clamped = clamp_yolo_box(xc, yc, w, h)
                if clamped is not None:
                    mapped.append((BANGLADESH_MAP[c], *clamped))
            if not mapped:
                continue
            stem = f"bd_{src_split}_{img_path.stem}"
            save_resized_file(img_path, OUT_DIR / "images" / dst_split / f"{stem}.jpg", apply_exif=True)
            write_yolo_labels(OUT_DIR / "labels" / dst_split / f"{stem}.txt", mapped)
            stats[f"kept_{dst_split}"] += 1

    print(
        f"  Bangladesh kept: train={stats['kept_train']}, val={stats['kept_val']} "
        f"(skipped_conflict={stats['skipped_conflict']})"
    )
    if clean_cache:
        shutil.rmtree(zip_dir, ignore_errors=True)
    return stats


def prepare_realdirt(rng: random.Random, clean_cache: bool) -> Counter:
    print("\n[2/5] Downloading berkimren/realdirt-waste-yolo (248 MB)...")
    zip_dir = CACHE_DIR / "realdirt"
    zip_path = Path(
        hf_hub_download(
            repo_id="berkimren/realdirt-waste-yolo",
            filename="RealDirt_EVREN_YOLO.zip",
            repo_type="dataset",
            local_dir=str(zip_dir),
        )
    )
    extract_dir = zip_dir / "extracted"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    base = extract_dir
    for cand in extract_dir.rglob("images"):
        if cand.is_dir() and (cand.parent / "labels").is_dir():
            base = cand.parent
            break

    img_dir = base / "images"
    lbl_dir = base / "labels"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    rng.shuffle(imgs)
    n_val = max(1, int(round(len(imgs) * 0.15)))
    val_set = set(imgs[:n_val])

    stats = Counter()
    for img_path in imgs:
        raw_labels = parse_yolo_txt(lbl_dir / f"{img_path.stem}.txt")
        mapped = []
        for c, xc, yc, w, h in raw_labels:
            if c not in REALDIRT_MAP:
                continue
            clamped = clamp_yolo_box(xc, yc, w, h)
            if clamped is not None:
                mapped.append((REALDIRT_MAP[c], *clamped))
        if not mapped:
            continue
        dst_split = "val" if img_path in val_set else "train"
        stem = f"rd_{img_path.stem}"
        save_resized_file(img_path, OUT_DIR / "images" / dst_split / f"{stem}.jpg")
        write_yolo_labels(OUT_DIR / "labels" / dst_split / f"{stem}.txt", mapped)
        stats[f"kept_{dst_split}"] += 1

    print(f"  RealDirt kept: train={stats['kept_train']}, val={stats['kept_val']}")
    if clean_cache:
        shutil.rmtree(zip_dir, ignore_errors=True)
    return stats


def prepare_dmedhi(rng: random.Random, clean_cache: bool) -> Counter:
    """Download dmedhi 640x640 Parquet (140 MB) — clean Glass, Metal, Cardboard, Paper."""
    print("\n[3/5] Downloading dmedhi/garbage-image-classification-detection (140 MB Parquet)...")
    pq_dir = CACHE_DIR / "dmedhi"
    caps = {
        "train": {2: 450, 4: 450, 3: 300},  # can, glass, paper_carton
        "val": {2: 80, 4: 80, 3: 60},
    }
    stats = Counter()
    for remote_file, dst_split in (
        ("data/train-00000-of-00001.parquet", "train"),
        ("data/validation-00000-of-00001.parquet", "val"),
    ):
        local_pq = Path(
            hf_hub_download(
                repo_id="dmedhi/garbage-image-classification-detection",
                filename=remote_file,
                repo_type="dataset",
                local_dir=str(pq_dir),
            )
        )
        table = pq.read_table(local_pq, columns=["image", "class_name", "bbox"])
        rows_by_cls: dict[int, list[int]] = defaultdict(list)
        cls_names = table["class_name"].to_pylist()
        bboxes_col = table["bbox"].to_pylist()

        for idx, (cname, blist) in enumerate(zip(cls_names, bboxes_col)):
            if cname not in DMEDHI_MAP or not blist:
                stats["skipped"] += 1
                continue
            rows_by_cls[DMEDHI_MAP[cname]].append(idx)

        imgs_col = table["image"].to_pylist()
        for cid, indices in rows_by_cls.items():
            rng.shuffle(indices)
            kept_cls = 0
            for idx in indices:
                if kept_cls >= caps[dst_split][cid]:
                    break
                img_dict = imgs_col[idx]
                raw_bytes = img_dict.get("bytes") if isinstance(img_dict, dict) else None
                if not raw_bytes:
                    continue
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        mapped = []
                        for bb in bboxes_col[idx]:
                            ybox = coco_xywh_to_yolo(bb, w, h)
                            if ybox is not None:
                                mapped.append((cid, *ybox))
                        if not mapped:
                            continue
                        stem = f"dm_{dst_split}_{idx:05d}"
                        save_pil_resized(im, OUT_DIR / "images" / dst_split / f"{stem}.jpg", apply_exif=False)
                        write_yolo_labels(OUT_DIR / "labels" / dst_split / f"{stem}.txt", mapped)
                        kept_cls += 1
                        stats[f"kept_{dst_split}_cls{cid}"] += 1
                except Exception:
                    continue

    print(
        f"  dmedhi kept: train(can={stats['kept_train_cls2']}, glass={stats['kept_train_cls4']}, "
        f"paper={stats['kept_train_cls3']}) | val(can={stats['kept_val_cls2']}, "
        f"glass={stats['kept_val_cls4']}, paper={stats['kept_val_cls3']})"
    )
    if clean_cache:
        shutil.rmtree(pq_dir, ignore_errors=True)
    return stats


def prepare_keremberke(rng: random.Random, clean_cache: bool) -> Counter:
    """Download keremberke/garbage-object-detection (176 MB ZIPs) — zero-conflict multi-object scenes."""
    print("\n[4/5] Downloading keremberke/garbage-object-detection (176 MB ZIPs)...")
    kb_dir = CACHE_DIR / "keremberke"
    caps = {
        "train": {2: 450, 4: 450, 3: 250},  # can, glass, paper_carton
        "val": {2: 80, 4: 80, 3: 50},
    }
    stats = Counter()

    for remote_zip, dst_split in (("data/train.zip", "train"), ("data/valid.zip", "val")):
        local_zip = Path(
            hf_hub_download(
                repo_id="keremberke/garbage-object-detection",
                filename=remote_zip,
                repo_type="dataset",
                local_dir=str(kb_dir),
            )
        )
        with zipfile.ZipFile(local_zip, "r") as zf:
            ann_files = [n for n in zf.namelist() if n.endswith(".json")]
            if not ann_files:
                continue
            coco = json.loads(zf.read(ann_files[0]))
            cat_id_to_name = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}
            anns_by_img: dict[int, list[dict]] = defaultdict(list)
            for ann in coco["annotations"]:
                anns_by_img[ann["image_id"]].append(ann)

            # Map basename -> full zip entry name
            zip_lookup = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}

            by_primary: dict[int, list[tuple[float, dict, list[tuple[int, float, float, float, float]]]]] = defaultdict(list)
            for im_info in coco["images"]:
                anns = anns_by_img.get(im_info["id"], [])
                if not anns:
                    continue
                names = {cat_id_to_name.get(a["category_id"], "") for a in anns}
                if names & KEREMBERKE_FORBIDDEN:
                    stats["skipped_conflict"] += 1
                    continue
                mapped = []
                max_area = 0.0
                for a in anns:
                    cname = cat_id_to_name.get(a["category_id"], "")
                    if cname not in KEREMBERKE_MAP:
                        continue
                    ybox = coco_xywh_to_yolo(a["bbox"], im_info["width"], im_info["height"])
                    if ybox is not None:
                        mapped.append((KEREMBERKE_MAP[cname], *ybox))
                        max_area = max(max_area, ybox[2] * ybox[3])
                if not mapped:
                    continue
                present = {m[0] for m in mapped}
                primary = 2 if 2 in present else (4 if 4 in present else 3)
                # Prefer multi-object / non-full-frame images first
                score = max_area - (0.35 if len(mapped) >= 2 else 0.0) + rng.uniform(0.0, 0.15)
                by_primary[primary].append((score, im_info, mapped))

            for primary_cls, cap in caps[dst_split].items():
                cands = by_primary[primary_cls]
                cands.sort(key=lambda x: x[0])
                kept = 0
                for _, im_info, mapped in cands:
                    if kept >= cap:
                        break
                    zname = zip_lookup.get(Path(im_info["file_name"]).name)
                    if not zname:
                        continue
                    try:
                        with Image.open(io.BytesIO(zf.read(zname))) as im:
                            stem = f"kb_{dst_split}_{im_info['id']:06d}"
                            save_pil_resized(im, OUT_DIR / "images" / dst_split / f"{stem}.jpg", apply_exif=False)
                            write_yolo_labels(OUT_DIR / "labels" / dst_split / f"{stem}.txt", mapped)
                            kept += 1
                            stats[f"kept_{dst_split}_cls{primary_cls}"] += 1
                    except Exception:
                        continue

    print(
        f"  keremberke kept: train(can={stats['kept_train_cls2']}, glass={stats['kept_train_cls4']}, "
        f"paper={stats['kept_train_cls3']}) | val(can={stats['kept_val_cls2']}, "
        f"glass={stats['kept_val_cls4']}, paper={stats['kept_val_cls3']}) "
        f"| skipped_conflict={stats['skipped_conflict']}"
    )
    if clean_cache:
        shutil.rmtree(kb_dir, ignore_errors=True)
    return stats


def prepare_taco(rng: random.Random, clean_cache: bool) -> dict[str, list[dict]]:
    """Fetch official pedropro/TACO annotations.json and download images directly from img.tacodataset.org.

    Uses 12 pooled HTTPS workers with per-image retries and skips already-saved images on resume,
    resizing each image directly in RAM to <=1280px (no 3 GB temp ZIP needed).
    """
    print("\n[5/5] Fetching official pedropro/TACO annotations.json...")
    ann_url = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
    coco = requests.get(ann_url, timeout=30).json()

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    records = []
    class_freq = Counter()
    for im_info in coco["images"]:
        url = im_info.get("flickr_url") or im_info.get("flickr_640_url")
        if not url:
            continue
        anns = anns_by_img.get(im_info["id"], [])
        clean_cats = [
            TACO_CLEAN_MAP[cat_id_to_name[a["category_id"]]]
            for a in anns
            if cat_id_to_name.get(a["category_id"], "") in TACO_CLEAN_MAP
        ]
        for cid in clean_cats:
            class_freq[cid] += 1
        rel_fn = im_info["file_name"]
        safe_stem = rel_fn.replace("/", "_").rsplit(".", 1)[0]
        records.append(
            {
                "stem": f"taco_{safe_stem}",
                "url": url,
                "fallback_url": im_info.get("flickr_640_url"),
                "im_info": im_info,
                "anns": anns,
                "clean_cats": clean_cats,
            }
        )

    # Stratify by rarest present target class (or -1 for background-only images)
    buckets: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        if not rec["clean_cats"]:
            buckets[-1].append(rec)
        else:
            rarest = min(rec["clean_cats"], key=lambda c: class_freq[c])
            buckets[rarest].append(rec)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for cls_key, items in sorted(buckets.items()):
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.10))) if n >= 5 else 0
        n_val = max(1, int(round(n * 0.15))) if n >= 4 else 0
        n_train = n - n_val - n_test
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    # Keep only 70 background-only images in train (saves ~240 irrelevant downloads & keeps balance sharp)
    pos_train = [r for r in splits["train"] if r["clean_cats"]]
    bg_train = [r for r in splits["train"] if not r["clean_cats"]]
    rng.shuffle(bg_train)
    splits["train"] = pos_train + bg_train[:70]

    # Also keep background-only images in val/test modest (~25 val, ~15 test) matching real ratio
    for sp, bg_cap in (("val", 25), ("test", 15)):
        pos_sp = [r for r in splits[sp] if r["clean_cats"]]
        bg_sp = [r for r in splits[sp] if not r["clean_cats"]]
        rng.shuffle(bg_sp)
        splits[sp] = pos_sp + bg_sp[:bg_cap]

    jobs: list[tuple[str, dict]] = []
    for sp in ("train", "val", "test"):
        for rec in splits[sp]:
            jobs.append((sp, rec))

    print(
        f"  TACO split plan: train={len(splits['train'])} (pos={len(pos_train)}), "
        f"val={len(splits['val'])}, test={len(splits['test'])} | downloading {len(jobs)} images (12 threads)..."
    )

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    def _process_one(job: tuple[str, dict]) -> tuple[bool, int]:
        split_name, rec = job
        stem = rec["stem"]
        out_img = OUT_DIR / "images" / split_name / f"{stem}.jpg"
        out_lbl = OUT_DIR / "labels" / split_name / f"{stem}.txt"

        # Reuse already downloaded image if present (fast resume!)
        raw_bytes: bytes | None = None
        if not (out_img.is_file() and out_img.stat().st_size > 1000 and out_lbl.is_file()):
            urls_to_try = [rec["url"]]
            if rec.get("fallback_url") and rec["fallback_url"] != rec["url"]:
                urls_to_try.append(rec["fallback_url"])
            for attempt in range(4):
                u = urls_to_try[0] if attempt < 3 else urls_to_try[-1]
                try:
                    resp = session.get(u, timeout=(15, 45))
                    if resp.status_code == 200 and len(resp.content) > 500:
                        raw_bytes = resp.content
                        break
                except Exception:
                    pass
                time.sleep(1.0 * (attempt + 1))
            if raw_bytes is None:
                return False, 0

        try:
            if raw_bytes is not None:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    raw_w, raw_h = im.size
                    im_exif = ImageOps.exif_transpose(im)
                    exif_w, exif_h = im_exif.size
                    im_info = rec["im_info"]
                    anns = rec["anns"]

                    ann_w = float(im_info.get("width") or exif_w)
                    ann_h = float(im_info.get("height") or exif_h)
                    max_x = max((a["bbox"][0] + a["bbox"][2] for a in anns), default=0.0)
                    max_y = max((a["bbox"][1] + a["bbox"][3] for a in anns), default=0.0)

                    use_exif = True
                    w_ref, h_ref = float(exif_w), float(exif_h)
                    if abs(ann_w - raw_w) <= 2 and abs(ann_h - raw_h) <= 2 and not (
                        abs(ann_w - exif_w) <= 2 and abs(ann_h - exif_h) <= 2
                    ):
                        use_exif = False
                        w_ref, h_ref = float(raw_w), float(raw_h)
                    elif (max_x > exif_w + 5 or max_y > exif_h + 5) and (
                        max_x <= raw_w + 5 and max_y <= raw_h + 5
                    ):
                        use_exif = False
                        w_ref, h_ref = float(raw_w), float(raw_h)

                    # Note: if fallback_url (640 thumb) was used, scale bboxes against COCO ann_w/ann_h
                    if abs(w_ref - ann_w) > 20 or abs(h_ref - ann_h) > 20:
                        w_ref, h_ref = ann_w, ann_h

                    clean_labels = []
                    strict_labels = []
                    for ann in anns:
                        cname = cat_id_to_name.get(ann["category_id"], "")
                        ybox = coco_xywh_to_yolo(ann["bbox"], w_ref, h_ref)
                        if ybox is None:
                            continue
                        if cname in TACO_CLEAN_MAP:
                            cid = TACO_CLEAN_MAP[cname]
                            if not (cname == "Broken glass" and (ybox[2] * ybox[3]) < 0.0005):
                                clean_labels.append((cid, *ybox))
                        if cname in TACO_STRICT_MAP:
                            strict_labels.append((TACO_STRICT_MAP[cname], *ybox))

                    save_pil_resized(im, out_img, apply_exif=use_exif)
                    write_yolo_labels(out_lbl, clean_labels)
            else:
                # Re-compute strict labels for eval dirs on resumed runs
                im_info = rec["im_info"]
                w_ref = float(im_info.get("width") or 1.0)
                h_ref = float(im_info.get("height") or 1.0)
                clean_labels = parse_yolo_txt(out_lbl)
                strict_labels = []
                for ann in rec["anns"]:
                    cname = cat_id_to_name.get(ann["category_id"], "")
                    if cname in TACO_STRICT_MAP:
                        ybox = coco_xywh_to_yolo(ann["bbox"], w_ref, h_ref)
                        if ybox is not None:
                            strict_labels.append((TACO_STRICT_MAP[cname], *ybox))

            if split_name in ("val", "test"):
                for eval_root, lbls in (
                    (TACO_CLEAN_DIR, clean_labels),
                    (TACO_STRICT_DIR, strict_labels),
                ):
                    e_img = eval_root / "images" / split_name / f"{stem}.jpg"
                    e_img.parent.mkdir(parents=True, exist_ok=True)
                    if e_img.exists():
                        e_img.unlink()
                    os.link(out_img, e_img)
                    write_yolo_labels(eval_root / "labels" / split_name / f"{stem}.txt", lbls)

            return True, len(raw_bytes) if raw_bytes is not None else 0
        except Exception:
            return False, 0

    t0 = time.perf_counter()
    done = 0
    ok = 0
    fail = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_process_one, j) for j in jobs]
        for fut in as_completed(futs):
            success, nbytes = fut.result()
            done += 1
            total_bytes += nbytes
            if success:
                ok += 1
            else:
                fail += 1
            if done % 100 == 0 or done == len(jobs):
                dt = max(1e-3, time.perf_counter() - t0)
                mb = total_bytes / 1e6
                print(
                    f"  [TACO] {done}/{len(jobs)} (ok={ok}, fail={fail}, "
                    f"{mb:.0f} MB, {mb / dt:.2f} MB/s, elapsed={dt/60:.1f}m)"
                )

    return splits


def apply_rare_class_oversampling() -> Counter:
    """Create 0-byte hardlinks in train/ to balance TACO rare classes (especially plastic_cup_container)."""
    print("\n[Balancing] Hardlink-oversampling TACO & rare plastic_cup_container in train split...")
    img_dir = OUT_DIR / "images" / "train"
    lbl_dir = OUT_DIR / "labels" / "train"
    added = Counter()

    taco_lbls = sorted(p for p in lbl_dir.glob("taco_*.txt") if "__os" not in p.stem)
    for lbl_path in taco_lbls:
        stem = lbl_path.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.is_file():
            continue
        labels = parse_yolo_txt(lbl_path)
        classes = {c for c, *_ in labels}
        if not classes:
            continue

        # plastic_cup_container (5) is TACO-exclusive -> 4x total (3 extra hardlinks)
        # Other TACO positive images -> 2x total (1 extra hardlink) to anchor outdoor litter domain
        extra_copies = 3 if 5 in classes else 1
        for k in range(1, extra_copies + 1):
            os_img = img_dir / f"{stem}__os{k}.jpg"
            os_lbl = lbl_dir / f"{stem}__os{k}.txt"
            if os_img.exists():
                os_img.unlink()
            if os_lbl.exists():
                os_lbl.unlink()
            os.link(img_path, os_img)
            os.link(lbl_path, os_lbl)
            added["cup_copies" if 5 in classes else "taco_copies"] += 1

    print(f"  Added hardlinks: cup_container_copies={added['cup_copies']}, general_taco_copies={added['taco_copies']}")
    return added


def write_yamls_and_stage2_manifests() -> None:
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))

    # 1. Stage 1 full merged multi-dataset YAML
    (OUT_DIR / "smartwaste_v2.yaml").write_text(
        f"path: {OUT_DIR.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )

    # 2. Stage 2 domain-focus manifest: TACO (incl oversampled) + Bangladesh outdoor + 500 clean can/glass aux
    # (Dark conveyor-belt RealDirt stays in Stage 1 only so Stage 2 calibrates tightly on natural scenes.)
    rng = random.Random(SEED)
    train_imgs = sorted((OUT_DIR / "images" / "train").glob("*.jpg"))
    stage2_train: list[str] = []
    aux_pool: list[Path] = []
    for p in train_imgs:
        if p.name.startswith("rd_"):
            continue
        if p.name.startswith(("dm_", "kb_")):
            aux_pool.append(p)
        else:
            stage2_train.append(str(p.resolve()))
    rng.shuffle(aux_pool)
    stage2_train.extend(str(p.resolve()) for p in aux_pool[:500])
    stage2_list = OUT_DIR / "stage2_train.txt"
    stage2_list.write_text("\n".join(stage2_train) + "\n", encoding="utf-8")

    # Stage 2 validates strictly on pure TACO val so best.pt maximizes real in-the-wild TACO mAP
    (OUT_DIR / "smartwaste_stage2_taco.yaml").write_text(
        f"path: {OUT_DIR.resolve()}\n"
        f"train: {stage2_list.resolve()}\n"
        f"val: {(TACO_CLEAN_DIR / 'images' / 'val').resolve()}\n"
        f"test: {(TACO_CLEAN_DIR / 'images' / 'test').resolve()}\n\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )

    # 4. Curated balanced 3,500-image manifests optimized for local Apple M4 MPS (~3 hrs total)
    rng_c = random.Random(SEED)
    all_train = sorted((OUT_DIR / "images" / "train").glob("*.jpg"))
    taco_base = [p for p in all_train if p.name.startswith("taco_") and "__os" not in p.name]
    taco_cup_os = []
    for p in taco_base:
        cls_set = {c for c, *_ in parse_yolo_txt(OUT_DIR / "labels" / "train" / f"{p.stem}.txt")}
        if 5 in cls_set:
            # Include 2 extra hardlink copies (3x total) for TACO-exclusive plastic_cup_container
            for k in (1, 2):
                cand = OUT_DIR / "images" / "train" / f"{p.stem}__os{k}.jpg"
                if cand.is_file():
                    taco_cup_os.append(cand)
    bd_all = [p for p in all_train if p.name.startswith("bd_")]
    rd_all = [p for p in all_train if p.name.startswith("rd_")]
    dm_all = [p for p in all_train if p.name.startswith("dm_")]
    kb_all = [p for p in all_train if p.name.startswith("kb_")]
    for grp in (bd_all, rd_all, dm_all, kb_all):
        rng_c.shuffle(grp)

    def _pick_balanced_aux(pool: list[Path], caps: dict[int, int]) -> list[Path]:
        picked: list[Path] = []
        counts = Counter()
        for p in pool:
            cls_set = {c for c, *_ in parse_yolo_txt(OUT_DIR / "labels" / "train" / f"{p.stem}.txt")}
            prim = 2 if 2 in cls_set else (4 if 4 in cls_set else (3 if 3 in cls_set else -1))
            if prim in caps and counts[prim] < caps[prim]:
                picked.append(p)
                counts[prim] += 1
        return picked

    dm_pick = _pick_balanced_aux(dm_all, {2: 260, 4: 260, 3: 110})
    kb_pick = _pick_balanced_aux(kb_all, {2: 260, 4: 260, 3: 100})
    bd_pick = bd_all[:850]
    rd_pick = rd_all[:200]

    stage1_curated = taco_base + taco_cup_os + bd_pick + rd_pick + dm_pick + kb_pick
    rng_c.shuffle(stage1_curated)
    s1_txt = OUT_DIR / "stage1_curated_3500.txt"
    s1_txt.write_text("\n".join(str(p.resolve()) for p in stage1_curated) + "\n", encoding="utf-8")

    (OUT_DIR / "smartwaste_v2_curated.yaml").write_text(
        f"path: {OUT_DIR.resolve()}\n"
        f"train: {s1_txt.resolve()}\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )

    # Stage 2 curated (~2,500 imgs): TACO (incl cup 3x) + Bangladesh outdoor + sharp can/glass aux (no dark conveyor)
    stage2_curated = (
        taco_base
        + taco_cup_os
        + bd_pick
        + _pick_balanced_aux(dm_all, {2: 140, 4: 140})
        + _pick_balanced_aux(kb_all, {2: 100, 4: 100})
    )
    rng_c.shuffle(stage2_curated)
    s2_txt = OUT_DIR / "stage2_curated_taco.txt"
    s2_txt.write_text("\n".join(str(p.resolve()) for p in stage2_curated) + "\n", encoding="utf-8")

    (OUT_DIR / "smartwaste_stage2_curated.yaml").write_text(
        f"path: {OUT_DIR.resolve()}\n"
        f"train: {s2_txt.resolve()}\n"
        f"val: {(TACO_CLEAN_DIR / 'images' / 'val').resolve()}\n"
        f"test: {(TACO_CLEAN_DIR / 'images' / 'test').resolve()}\n\n"
        f"names:\n{names_block}\n",
        encoding="utf-8",
    )
    print(
        f"  Curated manifests ready: stage1={len(stage1_curated)} imgs "
        f"(taco={len(taco_base)}+{len(taco_cup_os)}os, bd={len(bd_pick)}, rd={len(rd_pick)}, "
        f"dm={len(dm_pick)}, kb={len(kb_pick)}), stage2={len(stage2_curated)} imgs"
    )

    # 3. Pure TACO evaluation YAMLs (clean & strict)
    for eval_dir, fname in (
        (TACO_CLEAN_DIR, "taco_eval_clean.yaml"),
        (TACO_STRICT_DIR, "taco_eval_strict.yaml"),
    ):
        (eval_dir / fname).write_text(
            f"path: {eval_dir.resolve()}\n"
            f"train: images/val\n"
            f"val: images/val\n"
            f"test: images/test\n\n"
            f"names:\n{names_block}\n",
            encoding="utf-8",
        )


def print_audit_and_save_montage() -> dict:
    summary: dict = {}
    for label, root in (
        ("smartwaste_v2", OUT_DIR),
        ("taco_eval_clean", TACO_CLEAN_DIR),
        ("taco_eval_strict", TACO_STRICT_DIR),
    ):
        summary[label] = {}
        print(f"\n=== Dataset Audit: {label} ===")
        for split in ("train", "val", "test"):
            img_dir = root / "images" / split
            lbl_dir = root / "labels" / split
            if not img_dir.is_dir():
                continue
            imgs = sorted(img_dir.glob("*.jpg"))
            cls_boxes = Counter()
            cls_imgs = Counter()
            src_counts = Counter()
            for img_p in imgs:
                prefix = img_p.name.split("_")[0]
                src_counts[prefix] += 1
                lbls = parse_yolo_txt(lbl_dir / f"{img_p.stem}.txt")
                present = set()
                for c, *_ in lbls:
                    cls_boxes[c] += 1
                    present.add(c)
                for c in present:
                    cls_imgs[c] += 1
            split_info = {
                "images": len(imgs),
                "total_boxes": sum(cls_boxes.values()),
                "sources": dict(src_counts),
                "boxes_per_class": {CLASS_NAMES[i]: cls_boxes[i] for i in range(6)},
                "images_per_class": {CLASS_NAMES[i]: cls_imgs[i] for i in range(6)},
            }
            summary[label][split] = split_info
            print(f"  [{split}] images={len(imgs)}, boxes={sum(cls_boxes.values())}, sources={dict(src_counts)}")
            for i, name in enumerate(CLASS_NAMES):
                print(f"    {i} {name:24s}: {cls_boxes[i]:5d} boxes ({cls_imgs[i]:4d} imgs)")

    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render 4x4 visual sanity check montage across all sources
    colors = [
        (37, 99, 235),   # plastic_bottle
        (217, 119, 6),   # plastic_bag_wrapper
        (220, 38, 38),   # can
        (22, 163, 74),   # paper_carton
        (6, 182, 212),   # glass
        (147, 51, 234),  # plastic_cup_container
    ]
    rng = random.Random(SEED)
    train_imgs = sorted(p for p in (OUT_DIR / "images" / "train").glob("*.jpg") if "__os" not in p.name)
    by_src = defaultdict(list)
    for p in train_imgs:
        by_src[p.name.split("_")[0]].append(p)
    picked: list[Path] = []
    for src, k in (("taco", 4), ("bd", 3), ("rd", 3), ("dm", 3), ("kb", 3)):
        cand = by_src.get(src, [])
        rng.shuffle(cand)
        picked.extend(cand[:k])

    cell = 360
    grid = Image.new("RGB", (cell * 4, cell * 4), (24, 24, 27))
    for idx, img_p in enumerate(picked[:16]):
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
            w, h = im.size
            draw = ImageDraw.Draw(im)
            lbls = parse_yolo_txt(OUT_DIR / "labels" / "train" / f"{img_p.stem}.txt")
            for c, xc, yc, bw, bh in lbls:
                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h
                col = colors[c % len(colors)]
                draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
                draw.rectangle([x1, max(0, y1 - 14), x1 + len(CLASS_NAMES[c]) * 6 + 6, y1], fill=col)
                draw.text((x1 + 3, max(0, y1 - 13)), CLASS_NAMES[c], fill=(255, 255, 255))
            draw.rectangle([0, 0, 95, 16], fill=(0, 0, 0))
            draw.text((4, 2), img_p.name[:15], fill=(255, 255, 255))
            r, col_i = divmod(idx, 4)
            ox = col_i * cell + (cell - w) // 2
            oy = r * cell + (cell - h) // 2
            grid.paste(im, (ox, oy))
    montage_path = OUT_DIR / "sanity_montage.jpg"
    grid.save(montage_path, quality=88)
    print(f"\nSaved visual sanity montage -> {montage_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SmartWaste AI v2 multi-dataset YOLO corpus.")
    parser.add_argument("--clean-cache", action="store_true", help="Remove raw HF archives immediately after each step.")
    parser.add_argument(
        "--taco-only",
        action="store_true",
        help="Preserve existing auxiliary datasets in smartwaste_v2/ and only download/add TACO + rebuild manifests.",
    )
    parser.add_argument(
        "--fix-bangladesh",
        action="store_true",
        help="Re-export only Bangladesh (bd_*) images with raw pixel orientation (apply_exif=False) and refresh manifests.",
    )
    args = parser.parse_args()

    if args.fix_bangladesh:
        for sub in ("images", "labels"):
            for sp in ("train", "val"):
                pdir = OUT_DIR / sub / sp
                if pdir.is_dir():
                    for old_f in pdir.glob("bd_*"):
                        old_f.unlink()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        rng = random.Random(SEED)
        prepare_bangladesh(rng, args.clean_cache)
        write_yamls_and_stage2_manifests()
        print_audit_and_save_montage()
        if args.clean_cache and CACHE_DIR.exists():
            shutil.rmtree(CACHE_DIR, ignore_errors=True)
        return

    if args.taco_only:
        # Clean TACO eval dirs and oversampled hardlinks, preserving any already-downloaded taco_* files for resume
        for d in (TACO_CLEAN_DIR, TACO_STRICT_DIR):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "labels"):
            pdir = OUT_DIR / sub / "train"
            if pdir.is_dir():
                for old_f in pdir.glob("taco_*__os*"):
                    old_f.unlink()
    else:
        for d in (OUT_DIR, TACO_CLEAN_DIR, TACO_STRICT_DIR):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    if not args.taco_only:
        prepare_bangladesh(rng, args.clean_cache)
        prepare_realdirt(rng, args.clean_cache)
        prepare_dmedhi(rng, args.clean_cache)
        prepare_keremberke(rng, args.clean_cache)
    prepare_taco(rng, args.clean_cache)
    apply_rare_class_oversampling()
    write_yamls_and_stage2_manifests()
    print_audit_and_save_montage()

    if args.clean_cache and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        print(f"Cleaned raw cache at {CACHE_DIR}")


if __name__ == "__main__":
    main()
