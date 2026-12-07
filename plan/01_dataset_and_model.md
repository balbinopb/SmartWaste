# Plan 01 — Dataset, Model Training & Evaluation Protocol

*Covers Rubric Criteria 3 (25%), 4 (10%), and 6 (15%) — 50% of the final project grade.*

---

## 1. Dataset Curation & Preprocessing (TACO)

### 1.1 Source & Attribution
- **Dataset:** TACO (*Trash Annotations in Context*, Proença & Simões, 2020) — public dataset of littered waste in diverse real-world environments (grass, pavement, sand, indoor floors).
- **License & Citation:** Cite the original TACO paper and repository in both `README.md` and the Technical Report.

### 1.2 60-Class to 6-Class Mapping
TACO's raw 60 fine-grained categories suffer from extreme long-tail sparsity. Group relevant classes into **6 actionable waste categories** matching the SmartWaste backend (`CLASS_NAMES`):

| ID | Target Class | Representative TACO Raw Categories |
| :---: | :--- | :--- |
| `0` | `plastic_bottle` | Clear plastic bottle, Other plastic bottle, Plastic bottle cap |
| `1` | `plastic_bag_wrapper` | Plastic film, Crisp packet, Other plastic wrapper, Single-use carrier bag, Garbage bag |
| `2` | `can` | Drink can, Food can, Aerosol, Pop tab |
| `3` | `paper_carton` | Normal paper, Paper bag, Drink carton, Corrugated carton, Meal carton, Toilet tube |
| `4` | `glass` | Glass bottle, Broken glass, Glass jar |
| `5` | `plastic_cup_container` | Disposable plastic cup, Plastic lid, Other plastic container, Spread tub, Tupperware |

### 1.3 Cleaning, Splitting & Imbalance Handling
1. **Annotation Audit:** Remove corrupt/missing images, empty/invalid boxes (`w <= 0` or `h <= 0`), and verify EXIF orientation consistency before converting COCO polygons/bboxes to YOLO normalized `(class, xc, yc, w, h)` format.
2. **Leakage-Free Split:** Split at the **image level** (stratified by dominant class):
   - **Train:** 70–80%
   - **Validation:** 10–15% (used for hyperparameter & checkpoint selection)
   - **Test:** 10–15% (strictly held out until final evaluation!)
3. **Class Imbalance Documentation:** Plot class instance counts before/after grouping; note which classes are rare (typically `glass` or `plastic_cup_container`) and apply Ultralytics data augmentations (`mosaic`, `hsv_*`, random horizontal flip, scale jitter) during training.
4. **External Real-World Check (Bonus for 4/4):** Capture **10–20 photos of waste around Telkom University campus** (indoor hallway, outdoor grass, canteen table) and evaluate qualitative generalization on unseen local backgrounds.

---

## 2. Model Selection & Training Plan

### 2.1 Why YOLOv8n?
- **One-stage anchor-free architecture:** Fast enough for near real-time CPU inference (~100–180 ms/image on HF Spaces free tier) and lightweight (~6 MB `.pt` / ~12 MB `.onnx`).
- **Pretrained COCO transfer learning:** Converges quickly on ~1,500 TACO images without overfitting.

### 2.2 Required Experiment Matrix
Run and log **at least 2 configurations** so your Technical Report has a rigorous comparison:

| Experiment | Model | Dataset / Weights | Purpose |
| :--- | :--- | :--- | :--- |
| **Baseline** | Pretrained `yolov8n.pt` (COCO) | Zero-shot evaluated on overlapping classes (`bottle`, `cup`, `wine glass`) | Demonstrates why domain fine-tuning is needed (COCO misses wrappers, cans, cartons, crushed litter). |
| **Fine-tuned (Main)** | Fine-tuned `yolov8n.pt` (TACO 6-class) | Trained on TACO Train split (`imgsz=640`, `epochs=50–100`, `patience=20`) | Core production model (`models/best.pt`). |
| **Deployment Export** | Exported `best.onnx` (`imgsz=640`, `simplify=True`) | Exported from `best.pt` | Compare inference speed (ms) & accuracy (`mAP@50`) vs. PyTorch `.pt`. |

### 2.3 Export & Deploy Model to Hugging Face Spaces
Once `best.pt` is finalized:
```bash
# Export to ONNX for fastest CPU inference on HF Spaces
yolo export model=best.pt format=onnx imgsz=640 simplify=True
```
1. Upload `best.onnx` (and/or `best.pt`) to `https://huggingface.co/spaces/dafatsq/smartwaste-api/tree/main/models`.
2. Wait ~30 seconds for the Space to restart.
3. Verify `GET https://dafatsq-smartwaste-api.hf.space/health` returns `"model_loaded": true` and `"runtime": "onnxruntime"`.

---

## 3. Quantitative Evaluation Checklist (Save Plots & Tables for Report)

Run `model.val(data="taco.yaml", split="test", imgsz=640)` on the **held-out Test split** and record:
- [ ] Overall **Precision**, **Recall**, **F1-score**, **mAP@50**, and **mAP@50–95**
- [ ] **Per-class table:** Precision, Recall, `AP@50`, `AP@50–95`, and instance count for all 6 classes
- [ ] **Normalized Confusion Matrix** (`confusion_matrix_normalized.png`) — identify top class confusions (e.g., `plastic_bottle` vs `glass` or `plastic_cup_container`, background false negatives)
- [ ] **PR Curve** (`PR_curve.png`) and **F1-Confidence Curve** (`F1_curve.png`) — use the F1 curve peak to justify the default app confidence threshold (`0.25`)
- [ ] **Efficiency Metrics:** Model file size (MB), parameter count (~3.0M), average CPU inference latency (ms/image) on HF Spaces & local hardware

---

## 4. Qualitative Analysis Checklist (Success + Failure Cases)

Collect **6–8 annotated examples** for the report and presentation:
- **3–4 Success Cases:**
  1. Multiple distinct waste categories in one scene (e.g., bottle + can + wrapper).
  2. Natural outdoor background (grass/asphalt) showing localization accuracy.
  3. Local Telkom campus photo demonstrating real-world generalization.
- **3–4 Failure Cases (Crucial for 4/4 on Criterion 6!):**
  1. **Transparent / reflective objects** (`glass` or clear `plastic_bottle` blending into background).
  2. **Deformed / crushed / heavily occluded litter** (crumpled wrappers or overlapping trash piles).
  3. **Small / distant objects** (limited by `640×640` grid stride 8).
  4. **False positives / class confusion** (e.g., shiny metal confused with `can`, or clear cup confused with `plastic_bottle`) — explain *why* it happened and how future work (higher resolution, more balanced samples, multi-angle campus data) would fix it.
