# SmartWaste AI — System Design

## 1. Overview & Goals

**SmartWaste AI** is an interactive web application for detecting and classifying visible waste items in images using a custom-trained **YOLOv8n** object detector (fine-tuned on the **TACO — Trash Annotations in Context** dataset).

### Supported Waste Categories (6 Classes)
1. `plastic_bottle`
2. `plastic_bag_wrapper`
3. `can`
4. `paper_carton`
5. `glass`
6. `plastic_cup_container`

### Key System Requirements
- **Interactive Web UI:** Drag-and-drop image upload, camera capture / near real-time live scan, live confidence threshold adjustment, interactive bounding-box inspection, session analytics, and downloadable summaries (Annotated PNG, CSV, JSON).
- **Zero-Cost Cloud Hosting:** Decoupled **Vercel** frontend + **Hugging Face Spaces (Docker SDK)** AI inference backend (2 vCPU, 16 GB RAM free tier, auto-HTTPS).
- **Robust Error Handling:** Client- and server-side image validation, file size limits, structured API errors, and graceful handling of Hugging Face Spaces cold starts.

---

## 2. High-Level Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│  FRONTEND — Vercel (Next.js App Router + TypeScript + Tailwind)      │
│                                                                      │
│  Views: Dashboard │ Waste Detection (Upload + Camera) │ Analytics    │
│                                                                      │
│  • Client-side image validation & downscaling (max 1280px JPEG)      │
│  • HTML5 <canvas> bounding-box overlay with hover/row highlight      │
│  • Instant confidence-threshold filtering (0 ms, zero extra calls)   │
│  • Export Annotated PNG + CSV / JSON inspection summaries            │
│  • Session & history persistence via browser localStorage            │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTPS (CORS restricted to Vercel origin)
                                │ GET  /health
                                │ POST /api/v1/detect  (multipart/form-data)
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  AI BACKEND — Hugging Face Spaces (Docker SDK, 2 vCPU / 16 GB RAM)   │
│  Port 7860 · Auto-HTTPS (https://<user>-smartwaste-api.hf.space)     │
│                                                                      │
│  FastAPI + Uvicorn (--workers 1)                                     │
│  ├── Input Guard: MIME + Pillow magic-byte check, max 10 MB, RGB     │
│  ├── Concurrency Guard: asyncio.Semaphore(2) (matches 2 vCPUs)       │
│  ├── Model Singleton: YOLOv8n via ONNX Runtime CPU (or Ultralytics)  │
│  └── Postprocessing: returns JSON boxes (conf >= 0.05) + timing      │
│                                                                      │
│  Model Artifact: models/best.onnx (or models/best.pt) via Git LFS    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Design Decisions

### 3.1 JSON Detections + Client-Side `<canvas>` Rendering
Instead of returning a pre-rendered annotated PNG from the backend:
- The backend runs inference **once** at a low base floor (`conf_min=0.05`) and returns all candidate detections as structured JSON.
- The frontend draws bounding boxes on an HTML5 `<canvas>` and applies the user's confidence threshold (default `0.25`) locally.
- **Benefits:**
  - Dragging the confidence slider updates bounding boxes, KPI cards, and charts at 60 FPS with **zero additional API requests**.
  - Clicking or hovering a row in the prediction table highlights the corresponding bounding box on the image.
  - Lower bandwidth usage (small JSON payload instead of base64/binary PNG responses).

### 3.2 ONNX Runtime CPU (Recommended) vs. PyTorch/Ultralytics
Hugging Face Spaces provides **2 vCPU / 16 GB RAM** on the free tier, so either runtime fits comfortably in memory:
- **ONNX Runtime (`models/best.onnx`, exported via `yolo export model=best.pt format=onnx imgsz=640 simplify=True`):**
  - Smaller Docker image (~300 MB vs. ~2.5 GB with PyTorch), faster Space cold-start wakeup, and faster CPU inference (~100–180 ms/image).
- **Ultralytics (`models/best.pt`):**
  - Zero export step; drop-in compatible with the existing checkpoint loader (`utils/model_loader.py`).
- **Strategy:** Design `detector.py` behind a clean interface that loads `models/best.onnx` when present, with fallback to `models/best.pt`.

### 3.3 Input Modes & Near Real-Time Inference
Because Vercel serves over HTTPS by default, browser `navigator.mediaDevices.getUserMedia()` works without extra certificate setup:
1. **Image Upload:** Drag-and-drop / file picker (`JPG`, `JPEG`, `PNG`, `WEBP`).
2. **Camera Snapshot:** Capture a single frame from a phone or laptop camera.
3. **Throttled Live Scan (Auto-Scan):** Captures a `640px` JPEG frame and waits for the current `/api/v1/detect` response before dispatching the next frame, preventing request queue buildup on 2 vCPUs.

### 3.4 Downloadable Inspection Summaries
To support campus cleaning and waste inspection workflows:
- **Annotated Image (`.png`):** Exported directly from the browser `<canvas>` (`canvas.toBlob`).
- **Detection Summary (`.csv` / `.json`):** Generated client-side from the filtered detections (filename, timestamp, active threshold, per-class counts, average confidence, and itemized bounding boxes).

### 3.5 Cold-Start & Error Handling Strategy
Hugging Face Spaces free tier pauses after **48 hours of inactivity** (~20–40s cold start):
- On app load, the frontend polls `GET /health` with exponential backoff and displays a live server status indicator (`Model Ready` / `Waking AI server...` / `Unavailable`).
- The **Run Detection** button indicates wakeup state instead of failing silently.
- All backend errors return consistent JSON error payloads (`400`, `413`, `500`, `503`).

---

## 4. API Contract

### `GET /health`
Used by the frontend on initial load to wake the Hugging Face Space and inspect model metadata.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model": "yolov8n-smartwaste",
  "runtime": "onnxruntime",
  "input_size": 640,
  "classes": [
    "plastic_bottle",
    "plastic_bag_wrapper",
    "can",
    "paper_carton",
    "glass",
    "plastic_cup_container"
  ]
}
```

### `POST /api/v1/detect`
Runs YOLOv8n object detection on a single uploaded image.

**Request (`multipart/form-data`):**
| Field | Type | Required | Default | Description |
| :--- | :--- | :---: | :---: | :--- |
| `file` | File | Yes | — | Image (`image/jpeg`, `image/png`, `image/webp`), max 10 MB |
| `conf_min` | float | No | `0.05` | Minimum confidence floor returned to client (`0.01`–`0.95`) |
| `iou` | float | No | `0.45` | NMS IoU threshold (`0.10`–`0.95`) |

**Response (`200 OK`):**
```json
{
  "image": {
    "width": 1280,
    "height": 720
  },
  "inference_ms": 128.4,
  "model": "yolov8n-smartwaste",
  "detections": [
    {
      "id": 0,
      "class_id": 0,
      "class_name": "plastic_bottle",
      "confidence": 0.892,
      "bbox": [142.3, 210.5, 310.0, 540.2]
    }
  ]
}
```

**Error Responses:**
| HTTP Code | Cause | JSON Payload Example |
| :---: | :--- | :--- |
| `400` | Invalid/corrupted image or unsupported format | `{"detail": "Invalid or corrupted image file. Use JPG, PNG, or WEBP."}` |
| `413` | File exceeds 10 MB size limit | `{"detail": "File too large. Maximum allowed size is 10 MB."}` |
| `503` | Trained checkpoint missing or failed to load | `{"detail": "Model checkpoint not found at models/best.pt"}` |
| `500` | Unexpected inference error | `{"detail": "Inference failed unexpectedly."}` |

---

## 5. Request Lifecycle (Data Flow)

1. User drops/uploads an image (or captures a camera frame) in the Vercel frontend.
2. Frontend validates MIME type and file size (`<= 10 MB`), then optionally downscales images wider than `1280px` before upload.
3. Frontend sends `POST /api/v1/detect` (`conf_min=0.05`) to the Hugging Face Space.
4. Backend acquires `asyncio.Semaphore(2)`, reads and validates bytes via Pillow (`Image.open().convert("RGB")`), runs YOLOv8n inference at `640×640`, and returns JSON detections + `inference_ms`.
5. Frontend stores raw detections in state, filters them by the active confidence slider (`conf >= 0.25`), renders boxes on `<canvas>`, updates KPI cards & prediction table, and logs the summary into `localStorage` for the Dashboard & Analytics views.
6. User can adjust the threshold slider live (no API call), highlight individual objects, or download the annotated PNG / CSV / JSON report.

---

## 6. Repository Structure (Monorepo)

```text
SmartWaste/
├── systemDesign.md              # Architecture & API design (this document)
├── backend/                     # Deployed to Hugging Face Spaces (Docker SDK)
│   ├── README.md                # HF Spaces YAML frontmatter (sdk: docker, app_port: 7860)
│   ├── Dockerfile               # Python 3.11-slim, non-root user (UID 1000), EXPOSE 7860
│   ├── requirements.txt         # fastapi, uvicorn, python-multipart, pillow, numpy, onnxruntime/ultralytics
│   ├── app/
│   │   ├── main.py              # FastAPI app, CORS, lifespan loader, /health & /api/v1/detect
│   │   ├── detector.py          # Singleton YOLOv8n wrapper (ONNX Runtime / Ultralytics)
│   │   ├── schemas.py           # Pydantic response models
│   │   └── config.py            # Env vars (ALLOWED_ORIGINS, MODEL_PATH, MAX_FILE_MB)
│   └── models/
│       └── best.pt              # (or best.onnx) stored via Git LFS on HF Space
│
└── frontend/                    # Deployed to Vercel (Root Directory = frontend)
    ├── package.json
    ├── .env.example             # NEXT_PUBLIC_API_URL=https://<user>-smartwaste-api.hf.space
    └── src/
        ├── app/
        │   ├── layout.tsx       # Manrope + DM Sans fonts, metadata
        │   ├── globals.css      # Botanical emerald/sage design tokens
        │   └── page.tsx         # App shell (Dashboard / Detect / Analytics / About)
        ├── lib/
        │   ├── api.ts           # /health wakeup poller + /api/v1/detect client
        │   ├── export.ts        # Annotated PNG, CSV & JSON summary downloads
        │   ├── image.ts         # Client-side validation & max-1280px downscale
        │   └── types.ts         # Shared TypeScript interfaces & 6 waste classes
        └── components/
            ├── Sidebar.tsx           # Brand header, navigation, live ServerStatus pill
            ├── DetectionCanvas.tsx   # <canvas> box overlay, hover highlight, PNG export
            ├── CameraCapture.tsx     # Snapshot & throttled auto-scan webcam mode
            ├── DashboardView.tsx     # Session totals, category bars, recent scans
            ├── DetectView.tsx        # Upload/Camera, live slider, comparison view, table
            ├── AnalyticsView.tsx     # Per-class bar & SVG donut charts, confidence metrics
            └── AboutView.tsx         # Problem framing, TACO dataset, model card & HF guide
```

---

## 7. Deployment Configuration

### 7.1 Hugging Face Spaces (Backend)
- **Space SDK:** Docker (`app_port: 7860`).
- **Required `backend/README.md` YAML frontmatter:**
  ```yaml
  ---
  title: SmartWaste API
  sdk: docker
  app_port: 7860
  ---
  ```
- **Container Security:** Run as non-root user (`useradd -m -u 1000 user`) as required by Hugging Face Spaces.
- **Environment Variables (Space Settings → Variables):**
  - `ALLOWED_ORIGINS=https://<your-project>.vercel.app,http://localhost:3000`
  - `MAX_FILE_MB=10`
  - `MODEL_PATH=models/best.onnx` *(or `models/best.pt`)*

### 7.2 Vercel (Frontend)
- **Root Directory:** `frontend`
- **Framework Preset:** Next.js
- **Environment Variables:**
  - `NEXT_PUBLIC_API_URL=https://<hf-username>-smartwaste-api.hf.space`

### 7.3 Pre-Demo Operational Checklist
- Open the Vercel URL 2–3 minutes before any live presentation so `GET /health` wakes the Hugging Face Space from sleep.
- Verify the status badge reads **Model Ready** and test one sample image + camera capture before presenting.
