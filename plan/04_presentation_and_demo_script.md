# Plan 04 — Week 15 Presentation (8 Min) & Live Demo / Q&A Script (5 Min)

*Covers Week 15 Presentation & Demo Session (15% milestone weight + Criterion 8: 5%).*

---

## 1. Slide-by-Slide Script (Strictly 8 Minutes)

| Time | Slide(s) | Speaker | Key Talking Points |
| :---: | :--- | :--- | :--- |
| **0:00–1:00** | **1–2. Title & Problem** | Member 1 (Balbino) | Why campus/public litter auditing is slow; target users; why **object detection** (multi-item localization + counting) is required over classification. |
| **1:00–2:15** | **3–4. Dataset & Model** | Member 1 (Balbino) | TACO 60→6 class mapping, class imbalance & augmentations, why YOLOv8n + ONNX Runtime was chosen over two-stage detectors (speed + lightweight deployment). |
| **2:15–3:30** | **5. System Architecture** | Member 2 (Maliki) | Show Vercel (Next.js) ↔ HF Spaces (FastAPI + ONNX) diagram; highlight JSON boxes + `<canvas>` 0 ms slider filtering, camera mode, and security guards (`400`/`413`/`429`). |
| **3:30–5:30** | **6. LIVE DEMO** | Member 2 (Maliki) | Live walkthrough on `https://smartwaste-ai-delta.vercel.app` (see Runbook below). |
| **5:30–7:15** | **7–8. Evaluation & Failure Cases** | Member 3 (Almer) | Present baseline vs. fine-tuned `mAP@50`, per-class table, confusion matrix, latency (ms), AND walk through 2 real failure cases (why they failed & how to improve). |
| **7:15–8:00** | **9. Limitations & Conclusion** | Member 3 (Almer) | Key takeaways, realistic limitations, future work, and transition smoothly into Q&A. |

---

## 2. Live Demo Runbook (2 Minutes — Zero Surprises)

### Pre-Demo Checklist (Do 5 Minutes Before Your Turn!)
1. Open `https://dafatsq-smartwaste-api.hf.space/health` in a browser tab so the HF Space is **warm** and returns `"model_loaded": true`.
2. Open `https://smartwaste-ai-delta.vercel.app` and confirm the sidebar status pill is green (**AI Engine Ready**).
3. Prepare a local `demo_samples/` folder on your desktop with **4 files**:
   - `01_multi_waste.jpg` — Clear multi-object image (bottle + can + paper/wrapper) for primary demo.
   - `02_campus_real.jpg` — Real photo taken around campus.
   - `03_hard_case.jpg` — Tough case (e.g., transparent glass or cluttered pile) to demonstrate threshold trade-offs.
   - `04_invalid.jpg` — A tiny `.txt` file renamed to `.jpg` to prove robust error handling (`400`).
4. Keep a backup screen recording (60s MP4) on desktop just in case campus Wi-Fi drops.

### Live Demo Steps (During Presentation)
1. **Upload & Detect (30s):** Drop `01_multi_waste.jpg` → click **Run detection** → point out inference time (`ms`) and bounding boxes.
2. **Interactive Inspection (30s):** Drag the **Confidence Threshold slider** left/right (highlight 0 ms instant client-side filtering) and hover a table row to highlight that box on the image.
3. **Export & Analytics (25s):** Click **Summary CSV** / **Annotated PNG**, then open **Analytics** to show the updated class bar chart & donut chart.
4. **Camera or Error Handling (25s):** Either hold a bottle/cup in front of the laptop camera (**Camera → Capture & Detect**) OR upload `04_invalid.jpg` to showcase clean error handling.

---

## 3. 5-Minute Q&A Prep (All 3 Members Should Know Every Answer!)

> *Reminder from Brief Section 9: Instructors may direct technical questions to any individual team member to verify understanding.*

1. **Why did you choose YOLOv8n instead of Faster R-CNN or a larger YOLO (YOLOv8m/l)?**
   - Two-stage detectors like Faster R-CNN have higher computational overhead (~60 ms on GPU, >1,500 ms on CPU) and large weights (>160 MB). YOLOv8n is anchor-free, ~6–12 MB, and runs in ~150 ms even on free CPU hosting—making an interactive, publicly accessible web app feasible at \$0 cost.
2. **Why group TACO's 60 classes down to 6?**
   - Many of TACO's 60 categories have fewer than 10 instances (severe long-tail imbalance), which prevents stable convergence. Grouping into 6 practical recycling/audit categories (`plastic_bottle`, `plastic_bag_wrapper`, `can`, `paper_carton`, `glass`, `plastic_cup_container`) gives enough samples per class and matches real sorting bins.
3. **How does the confidence slider work instantaneously without slowing down the server?**
   - The FastAPI backend runs YOLO once at a low floor (`conf_min=0.05`) and returns all candidate boxes as lightweight JSON. The Next.js frontend filters by the slider value and redraws `<canvas>` locally in 0 ms.
4. **How do you prevent duplicate boxes around the same waste item?**
   - Per-class **Non-Maximum Suppression (NMS)** with `IoU = 0.45`: boxes are sorted by confidence, the highest-scoring box is kept, and any overlapping same-class box with `IoU > 0.45` is discarded.
5. **What is your model's biggest weakness and how would you fix it?**
   - Cite your actual lowest-AP class from evaluation (typically transparent `glass` or crumpled `plastic_bag_wrapper` / tiny distant litter). Explain concrete fixes: collecting more local campus lighting/angle data, training at higher input resolution (e.g., `800–1024px`) for small objects, and oversampling minority classes.
6. **How did you handle security / invalid user input?**
   - Client + server MIME checks, Pillow magic-byte `verify()`, EXIF auto-rotation, 10 MB size cap (`413`), concurrency cap (`Semaphore(2)`), per-IP rate limiting (`30 req/min`, `429`), locked CORS (`ALLOWED_ORIGINS`), and zero files written to disk.
