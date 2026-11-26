# SmartWaste

SmartWaste is a Streamlit web application for detecting six waste categories in images using a custom trained YOLOv8 model. Inference, counts, tables, and charts use model predictions; the app does not create sample detection data.

## Requirements

- Python 3.10 or 3.11
- The trained Ultralytics checkpoint `best.pt`
- A supported CPU or CUDA PyTorch installation (CPU works, but inference may be slower)

## Install and run

From this project directory, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`). For a CUDA setup, install the PyTorch build matching your CUDA version from the official PyTorch instructions before installing the remaining requirements.

## Model checkpoint

Put the custom-trained checkpoint here:

```text
models/best.pt
```

The app loads this file using Ultralytics YOLO and caches the model with `st.cache_resource`, so uploads do not reload it. If the file is missing, the dashboard stays available and the app displays a clear message; detection requires the checkpoint.

This workspace included a checkpoint at `model/best.pt`; it was copied to `models/best.pt` for the configured application path. Replace it only with the intended trained checkpoint if needed.

## Features

- Dashboard with real current-session detection totals and recent activity
- Upload JPG, JPEG, PNG, or WEBP images and set a confidence threshold
- Original and annotated image views; download the annotated PNG
- Prediction table with class, confidence, and bounding box coordinates
- Per-class counts, average confidence, and session analytics charts
- About page describing the model, TACO dataset, and supported labels

The six labels are `plastic_bottle`, `plastic_bag_wrapper`, `can`, `paper_carton`, `glass`, and `plastic_cup_container`. Session analytics clear when the Streamlit session ends. Predictions depend on the trained checkpoint, image quality, and training distribution.
