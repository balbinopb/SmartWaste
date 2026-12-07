---
title: SmartWaste API
sdk: gradio
app_file: app.py
---

# SmartWaste AI — Inference Backend

FastAPI + Gradio inference service for **SmartWaste AI** (YOLOv8n trained on the TACO waste dataset), configured for the **free Hugging Face Spaces (Gradio SDK, CPU Basic)** tier.

## Endpoints

- `GET /health` — Model readiness & class list
- `POST /api/v1/detect` — Run YOLOv8n detection (`multipart/form-data`: `file`, `conf_min`, `iou`)
- `GET /docs` — Interactive Swagger API documentation
- `GET /` — Lightweight Gradio status page

## Model Checkpoint

Upload your trained checkpoint into `models/`:
- `models/best.onnx` *(recommended — faster CPU inference)*
- or `models/best.pt` *(Ultralytics YOLOv8 checkpoint)*

## Environment Variables (Space Settings → Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated CORS origins (add your Vercel URL) |
| `MODEL_PATH` | *(auto: `models/best.onnx` then `models/best.pt`)* | Optional explicit path to checkpoint |
| `MAX_FILE_MB` | `10` | Maximum uploaded image size in MB |
