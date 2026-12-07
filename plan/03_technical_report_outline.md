# Plan 03 — Technical Report Outline (4–8 Pages)

*Deliverable 3: PDF submitted on LMS by end of Week 14. Covers Rubric Criteria 1 (15%), 2 (5%), 3 (25%), 4 (10%), 6 (15%), and 7 (10%).*

---

## Target Length & Formatting
- **Length:** 6–7 pages (comfortably inside the 4–8 page requirement; concise, figure-rich, zero filler).
- **Format:** Clean 2-column IEEE or 1-column academic template, exported to PDF with sharp figures (≥300 DPI) and clickable repository/demo links.

---

## Section-by-Section Blueprint

### Title, Authors & Abstract (~0.4 page)
- **Title:** *SmartWaste AI: An End-to-End YOLOv8 Web Application for Automated Waste Detection and Inspection Reporting*
- **Abstract (150–200 words):** Problem (manual litter auditing is slow), approach (fine-tuned YOLOv8n on 6-class TACO deployed via ONNX/FastAPI on HF Spaces + Next.js on Vercel), headline quantitative results (`mAP@50`, `mAP@50–95`, latency ms), and key finding/limitation.

### 1. Introduction & Problem Definition (~0.7 page) — *Rubric Criterion 1 (15%)*
- **Problem:** Improper waste disposal in campuses and public spaces makes auditing and cleanup sorting time-consuming.
- **Target Users:** Campus cleaning teams, environmental clubs, facility managers, community volunteers.
- **Why Object Detection (Not Classification)?** Real litter scenes contain **multiple overlapping items of different materials** in one image; users need **bounding boxes + per-category counts**, which image classification cannot provide.
- **Originality / Contribution:** Moves beyond a static Kaggle notebook into an interactive reporting workflow (camera capture, instant 0 ms client-side threshold exploration, interactive box highlighting, downloadable PNG/CSV/JSON cleanup audit summaries, and production cloud deployment).

### 2. Related Work (~0.7 page) — *Rubric Criterion 2 (5%)*
Cite and compare **at least 3–4 core references** in a compact comparison table + paragraph:
1. **Proença & Simões (2020) — TACO Dataset:** *TACO: Trash Annotations in Context for Litter Detection* (introduces the dataset & Mask R-CNN baseline).
2. **Ren et al. (2015) — Faster R-CNN** (two-stage accuracy vs. speed trade-off; too heavy for free CPU web hosting).
3. **Jocher et al. (2023) — Ultralytics YOLOv8** (anchor-free one-stage detector; high speed-to-accuracy ratio for web/edge deployment).
4. **Prior Waste Detection Studies** (e.g., TrashNet [Yang & Thung 2016] — single-object classification on clean backgrounds vs. our multi-object in-the-wild TACO detection + reporting app).

### 3. Dataset & Preprocessing (~0.8 page) — *Rubric Criterion 4 (10%)*
- TACO dataset overview (image count, environments, license).
- **Table 1:** Mapping of TACO raw classes → 6 SmartWaste categories + instance counts per class.
- **Figure 1:** Class distribution bar chart highlighting imbalance.
- Cleaning steps (EXIF normalization, invalid bbox removal), Train/Val/Test split ratios, and training augmentations (`mosaic`, color jitter, flips).

### 4. Methodology & System Architecture (~1.2 pages) — *Rubric Criteria 3 (25%) & 5 (15%)*
- **4.1 Model Architecture & Training:** YOLOv8n backbone/neck/anchor-free head, `640×640` input, transfer learning hyperparameters (optimizer, lr, epochs, batch size), and ONNX export (`simplify=True`).
- **4.2 End-to-End Application Architecture:**
  - **Figure 2:** Clean system architecture diagram (Vercel Next.js frontend ↔ HF Spaces FastAPI/Gradio + ONNX Runtime backend).
  - Explain key engineering choices: JSON boxes at `conf_min=0.05` + client-side `<canvas>` rendering for 0 ms slider filtering, EXIF auto-rotation, `Semaphore(2)` concurrency cap, per-IP rate limiting (`30 req/min`), and `400`/`413`/`429`/`503` error handling.
  - **Figure 3:** Annotated screenshot of the live SmartWaste web UI (Dashboard + Detection comparison view).

### 5. Experiments & Results (~1.5 pages) — *Rubric Criterion 6 (15%)*
- **5.1 Evaluation Protocol:** Metrics definitions (`IoU`, `Precision`, `Recall`, `mAP@50`, `mAP@50–95`, latency ms).
- **5.2 Quantitative Results:**
  - **Table 2:** Baseline pretrained YOLOv8n vs. Fine-tuned YOLOv8n (`.pt` vs. `.onnx`) — mAP, P, R, model size (MB), CPU latency (ms).
  - **Table 3:** Per-class test performance across all 6 categories.
  - **Figure 4:** Confusion Matrix + PR / F1-Confidence curves (justifying default `conf = 0.25`).
- **5.3 Qualitative Analysis (Successes & Failure Cases):**
  - **Figure 5:** 2×2 grid of successful detections (TACO test + local campus photos).
  - **Figure 6:** 2×2 grid of **failure cases** (transparent glass, crushed/occluded plastic wrappers, small distant objects, false positive) with concrete technical explanations.

### 6. Discussion, Limitations & Future Work (~0.5 page)
- Honest analysis of weak classes (e.g., `glass` transparency, small litter at stride 8), CPU vs. GPU latency trade-offs, and HF Spaces 48h sleep cold starts.
- Concrete future improvements: collecting local Indonesian/campus litter samples, testing YOLOv8s/YOLO11s, adding client-side WebGPU ONNX inference, and persisting reports to a database.

### 7. Conclusion (~0.3 page)
- Summarize achieved objectives, key metrics, and live application impact.

### 8. References & Individual Contribution Statement (~0.4 page)
- Properly formatted references (TACO, YOLOv8, Faster R-CNN, TrashNet, etc.) + explicit attribution for all open-source tools.
- **Individual Contribution Breakdown** (required by Section 5 & Section 9 of the Brief): clear bullet points stating each of the 3 members' exact work.
