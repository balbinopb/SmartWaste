from pathlib import Path
import streamlit as st
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/"models"/"best.pt"

def checkpoint_status():
    if not MODEL_PATH.is_file():
        return f"Model checkpoint not found at `{MODEL_PATH}`. Add the trained `best.pt` file to the `models` directory to enable detection."
    return None

@st.cache_resource(show_spinner="Loading trained YOLOv8 model…")
def load_model():
    """Load the trained model once per Streamlit process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model checkpoint is missing: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))
