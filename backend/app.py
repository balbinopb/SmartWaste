"""Hugging Face Spaces (Gradio SDK / ZeroGPU) entrypoint mounting FastAPI + Gradio UI."""
from __future__ import annotations

import os

# Disable Gradio's Node.js SSR server so it does not bind port 7860 before Uvicorn does
os.environ["GRADIO_SSR_MODE"] = "False"

try:
    import spaces

    _gpu = spaces.GPU
except ImportError:
    def _gpu(fn):  # type: ignore[misc]
        return fn

import gradio as gr
import uvicorn

from smartwaste_api.config import CLASS_NAMES
from smartwaste_api.detector import detector
from smartwaste_api.main import app as fastapi_app


def _status_markdown() -> str:
    if detector.is_loaded:
        return (
            f"### SmartWaste AI API — Ready\n"
            f"- **Model:** `{detector.model_name}` (`{detector.runtime}`)\n"
            f"- **Classes:** {', '.join(f'`{c}`' for c in detector.class_names)}\n"
            f"- **Endpoints:** `GET /health` · `POST /api/v1/detect` · `GET /docs`"
        )
    return (
        f"### SmartWaste AI API — Checkpoint Missing\n"
        f"- **Status:** {detector.status_message or 'Place `best.onnx` or `best.pt` inside `models/`.'}\n"
        f"- **Configured Classes:** {', '.join(f'`{c}`' for c in CLASS_NAMES)}\n"
        f"- **Endpoints:** `GET /health` · `POST /api/v1/detect` · `GET /docs`"
    )


@_gpu
def _check_runtime() -> str:
    return _status_markdown()


with gr.Blocks(title="SmartWaste AI API") as demo:
    gr.Markdown("# SmartWaste AI — Inference Backend")
    status_box = gr.Markdown(value=_status_markdown)
    refresh_btn = gr.Button("Refresh Status")
    refresh_btn.click(fn=_check_runtime, outputs=status_box)


HOST = os.getenv("GRADIO_SERVER_NAME") or "0.0.0.0"
PORT = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")

# Mount Gradio at `/` while preserving FastAPI routes (`/health`, `/api/v1/detect`, `/docs`)
app = gr.mount_gradio_app(
    fastapi_app,
    demo,
    path="/",
    server_name=HOST,
    server_port=PORT,
)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        workers=1,
    )
