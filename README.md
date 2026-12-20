# SmartWaste AI

Real-time object detection and sorting-bin counting for six recyclable waste streams in cluttered real-world scenes — built for community waste-bank (*bank sampah*) operators and clean-up volunteers.

- **Live Web Application (Vercel):** https://smartwaste-ai-delta.vercel.app
- **Live Inference API (Hugging Face Spaces, `zero-a10g`):** https://dafatsq-smartwaste-api.hf.space (`/health`, `/docs`, `/api/v1/detect`)
- **Course:** Computer Vision (`CAK4WBB3-BS1IF-47-GAB02`), Telkom University — Group **a day in my life**

## Supported Recyclable Classes

| ID | Canonical Class | Example Items |
| :-: | :--- | :--- |
| `0` | `plastic_bottle` | Clear & colored PET bottles, beverage bottles |
| `1` | `plastic_bag_wrapper` | Plastic film, snack wrappers, carrier & garbage bags |
| `2` | `can` | Aluminum drink cans, tin food cans |
| `3` | `paper_carton` | Paper, corrugated cardboard, drink & meal cartons, paper bags |
| `4` | `glass` | Glass bottles, jars, broken glass |
| `5` | `plastic_cup_container` | Disposable plastic/foam cups, food containers, tubs |

## Verified Benchmark Progression

All metrics are evaluated on strictly zero-leakage held-out splits using standard COCO evaluation (`agnostic_nms=False`), while production inference runs with class-agnostic NMS (`agnostic_nms=True`, IoU `0.45`) to eliminate duplicate cross-class boxes.

| Model & Stage | Split | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| v1 `YOLOv8n @ 640 px` (14-cat TACO) | Held-Out TACO Val (`150` imgs) | `0.323` | `0.369` | `0.344` | `0.312` | `0.221` |
| v1 `YOLOv8n @ 640 px` (14-cat TACO) | Held-Out TACO Test (`150` imgs) | `0.436` | `0.275` | `0.337` | `0.303` | `0.243` |
| v1 `YOLOv8n @ 640 px` (14-cat TACO) | Unseen Multi-Source Val (`973` imgs) | `0.355` | `0.215` | `0.268` | `0.192` | `0.143` |
| v2 `YOLO11s @ 800 px` (Stage 1, Multi-Source) | Unseen Multi-Source Val (`973` imgs) | `0.616` | `0.492` | `0.547` | `0.525` | `0.350` |
| **v2 `YOLO11s @ 800 px` (Stage 2, Deployed)** | **Held-Out TACO Val (`203` imgs)** | **`0.513`** | **`0.383`** | **`0.439`** | **`0.392`** | **`0.307`** |
| **v2 `YOLO11s @ 800 px` (Stage 2, Deployed)** | **Held-Out TACO Test (`134` imgs)** | **`0.418`** | **`0.375`** | **`0.395`** | **`0.340`** | **`0.253`** |
| **v2 `YOLO11s @ 800 px` (Stage 2, Deployed)** | **Unseen Multi-Source Val (`973` imgs)** | **`0.563`** | **`0.459`** | **`0.506`** | **`0.482`** | **`0.333`** |

- **Deployed Checkpoint:** `models/best.pt` (`YOLO11s`, `9.43 M` parameters, `18.28 MB`, `800 × 800 px`)
- **Inference Speed:** `56–66 ms` warm GPU on Hugging Face Spaces (`zero-a10g`), `61.5–84.0 ms` CPU on Apple M4
- **Multi-Threshold Stability:** `0` false positives across `0.15–0.70` confidence thresholds on all four held-out sample scenes in `frontend/public/samples/`

## Repository Structure

```text
SmartWaste/
├── frontend/                              # Production Next.js 16 + TypeScript web app (Vercel)
│   ├── src/                               # Detection studio, camera/upload UI, analytics & research sections
│   ├── public/samples/                    # 4 strictly held-out real-world verification images
│   └── package.json                       # Frontend dependencies
├── backend/                               # Production FastAPI inference service (HF Spaces)
│   ├── smartwaste_api/
│   │   ├── main.py                        # /health, /api/v1/detect, EXIF & image validation
│   │   └── detector.py                    # Ultralytics YOLO11s / ONNX loader with agnostic_nms=True
│   └── requirements.txt                   # Backend dependencies
├── training/                              # Iteration 2 multi-source pipeline & evaluation
│   ├── SmartWaste_AI_YOLO11s_Pipeline.ipynb  # Single self-contained end-to-end notebook (executed)
│   ├── prepare_dataset.py                 # 5-source dataset downloader, polygon-to-bbox & manifests
│   ├── train.py                           # Two-stage YOLO11s @ 800 px training (AdamW + cosine LR)
│   └── evaluate.py                        # Multi-split COCO evaluation & latency benchmark
├── models/
│   └── best.pt                            # Deployed YOLO11s @ 800 px weights (18.28 MB)
├── app.py, components/, utils/            # Original Streamlit prototype (Iteration 1)
├── tests/test_app.py                      # 24 automated validation, inference & UI tests
├── requirements.txt                       # Root Python dependencies (Streamlit prototype & tests)
└── .github/workflows/sync-hf-space.yml    # Automated sync of models/ & backend/ to HF Spaces
```

## Setup & Local Run Instructions

### 1. FastAPI Inference Backend (`backend/`)

Requires Python `3.10+` and `models/best.pt` (included in this repository).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r backend/requirements.txt

PYTHONPATH=backend uvicorn smartwaste_api.main:app --host 0.0.0.0 --port 7860
```

Verify health at `http://localhost:7860/health` and interactive OpenAPI docs at `http://localhost:7860/docs`.

### 2. Next.js Web Frontend (`frontend/`)

Requires Node.js `20+`.

```bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://localhost:7860 npm run dev
```

Open `http://localhost:3000`. Without `NEXT_PUBLIC_API_BASE_URL`, the frontend defaults to the live Hugging Face Spaces API.

### 3. Reproducing Training & Evaluation (Single Notebook)

Open [`training/SmartWaste_AI_YOLO11s_Pipeline.ipynb`](training/SmartWaste_AI_YOLO11s_Pipeline.ipynb) in Google Colab (T4/L4/A100 GPU) or local Jupyter (Apple Silicon MPS / CUDA) and run all cells. The notebook handles:

1. Dependency check and hardware auto-detection (`CUDA` FP16 AMP / `MPS` FP32 / `CPU`)
2. Automated download and harmonization of all 5 open-access waste datasets (`38`-category TACO + 4 CC BY 4.0 datasets, polygon-to-bbox conversion, EXIF guard, stratified zero-leakage splits)
3. Class-balance audit and inline 4×4 bounding-box visual sanity montage
4. Two-stage `YOLO11s @ 800 px` training (`FORCE_RETRAIN = False` auto-trains on clean runtimes and reuses checkpoints locally)
5. Learning-curve plots, 4-split COCO evaluation, normalized confusion matrix, PR curve, and `agnostic_nms=True` qualitative verification

Equivalent standalone CLI scripts are also available in `training/prepare_dataset.py`, `training/train.py`, and `training/evaluate.py`.

### 4. Original Streamlit Prototype & Automated Tests

```bash
pip install -r requirements.txt
pytest -q                # Runs 24 input-validation, inference & UI tests
streamlit run app.py     # Opens local Streamlit UI at http://localhost:8501
```

## Third-Party Models, Datasets & License Attribution

All external pretrained weights, frameworks, and public datasets used in SmartWaste AI are credited below in compliance with open-source licensing and academic integrity guidelines:

| Asset | Role in SmartWaste AI | License | Source / Citation |
| :--- | :--- | :--- | :--- |
| **TACO Dataset** | Primary outdoor litter training & strictly held-out val/test benchmark (`38` categories) | MIT (annotations) / Flickr uploaders' terms | Proença & Simões, 2020 ([github.com/pedropro/TACO](https://github.com/pedropro/TACO)) |
| **Bangladesh Recyclable Waste YOLO** | Iteration 2 multi-source training & unseen validation (polygon-to-bbox converted) | CC BY 4.0 | [huggingface.co/datasets/berkimren/bangladesh-recyclable-waste-yolo](https://huggingface.co/datasets/berkimren/bangladesh-recyclable-waste-yolo) |
| **RealDirt Waste YOLO** | Iteration 2 Stage 1 bottles/cans/glass training & unseen validation | CC BY 4.0 | [huggingface.co/datasets/berkimren/realdirt-waste-yolo](https://huggingface.co/datasets/berkimren/realdirt-waste-yolo) |
| **Garbage Image Classification & Detection** | Iteration 2 multi-source glass/metal/paper training & unseen validation | CC BY 4.0 | [huggingface.co/datasets/dmedhi/garbage-image-classification-detection](https://huggingface.co/datasets/dmedhi/garbage-image-classification-detection) |
| **Garbage Object Detection** | Iteration 2 multi-source glass/metal/paper training & unseen validation | CC BY 4.0 | [huggingface.co/datasets/keremberke/garbage-object-detection](https://huggingface.co/datasets/keremberke/garbage-object-detection) |
| **Ultralytics YOLOv8 & YOLO11** | Detector architectures, COCO pretrained weights (`yolov8n.pt`, `yolo11s.pt`), training & COCO evaluation | AGPL-3.0 | Jocher et al., 2023–2024 ([github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)) |
| **Microsoft COCO** | Upstream pretraining dataset for YOLO initial weights | CC BY 4.0 | Lin et al., ECCV 2014 |
| **Next.js / React / Tailwind CSS** | Production web application frontend | MIT | Vercel / Meta / Tailwind Labs |
| **FastAPI / Uvicorn / Pydantic** | Production inference REST API | MIT / BSD-3 | Tiangolo / Encode / Pydantic |
| **Streamlit** | Iteration 1 prototype interface | Apache 2.0 | Snowflake Inc. |

## Team

- **Balbino Pedro Baptista** (`103012350551`) — Project conceptualization, methodology, Iteration 1 TACO cleaning/class design & `YOLOv8n` two-stage training, error analysis, and technical report.
- **Maliki Kadafa Tsaqif** (`103012340185`) — Web application & UI/UX development, Next.js (Vercel) & FastAPI (Hugging Face Spaces) production deployment, Iteration 2 multi-source dataset harmonization, `YOLO11s @ 800 px` training & single-file notebook.
- **Almer Akbar Alqifari** (`103012340484`) — Literature review, application testing & error-handling verification, debugging, result validation, documentation support, and live demo.
