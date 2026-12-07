FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user --upgrade pip && \
    pip install --user -r requirements.txt && \
    pip install --user --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install --user --no-deps ultralytics && \
    pip install --user opencv-python-headless pyyaml requests scipy matplotlib tqdm psutil

COPY --chown=user smartwaste_api ./smartwaste_api
COPY --chown=user app.py ./app.py
COPY --chown=user models ./models

EXPOSE 7860

CMD ["uvicorn", "smartwaste_api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
