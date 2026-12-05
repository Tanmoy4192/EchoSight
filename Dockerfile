FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    ECHOSIGHT_DETECTOR__DEVICE=cpu \
    ECHOSIGHT_DETECTOR__MODEL_PATH=yolo26n.pt

WORKDIR /app

# System dependencies for OpenCV headless and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first so Ultralytics stays lean (~1.2 GB vs ~5 GB CUDA)
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y opencv-python || true \
    && pip install --no-cache-dir opencv-python-headless>=4.10.0

# Pre-download nano weights so container startup is instant
RUN mkdir -p /tmp/matplotlib /tmp/ultralytics \
    && python -c "from ultralytics import YOLO; YOLO('yolo26n.pt'); YOLO('yolov8n.pt')" \
    && chmod -R 777 /tmp/matplotlib /tmp/ultralytics

COPY . .

# Ensure runtime audio cache is writable when platforms (e.g. HF Spaces) run as non-root uid 1000
RUN mkdir -p /app/audio/cache && chmod -R 777 /app/audio/cache

EXPOSE 8000 7860

CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*'"]
