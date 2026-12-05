FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    ECHOSIGHT_DETECTOR__DEVICE=cpu \
    ECHOSIGHT_DETECTOR__MODEL_PATH=models/yolo26n.onnx

WORKDIR /app

# Minimal system libraries for headless OpenCV and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "from vision.detector import ensure_onnx_model; ensure_onnx_model('models/yolo26n.onnx')" \
    && mkdir -p /app/audio/cache /tmp/matplotlib \
    && chmod -R 777 /app/audio/cache /tmp/matplotlib

EXPOSE 8000 7860

CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*'"]
