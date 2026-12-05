# EchoSight v2 Architecture

```mermaid
flowchart LR
    Phone["Phone Browser (480p JPEG, 5-10 fps)"] -->|WebSocket /ws/stream| Queue["Latest-Frame-Only Queue (drop stale)"]
    Webcam["Local Webcam / Video (main.py)"] --> Core
    Queue --> Core["Shared Pipeline (app/pipeline.py)"]

    subgraph Core
        Det["YOLO Detector (yolov8n / yolo26n / ONNX)"] --> Filt["DetectionFilter (conf, min size, aspect ratio, N-frame confirm)"]
        Filt --> Trk["SimpleTracker (IoU IDs + approaching growth)"]
        Trk --> Fus["Fusion (left / ahead / right)"]
        Trk --> Dep["DepthEstimator (calibrated per-class pinhole + per-track smoothing)"]
        Fus --> Dec["DecisionEngine (hazard x closeness x approaching x in-path + cooldowns)"]
        Dep --> Dec
    end

    Dec -->|Top Alert Text| Msg["Multilingual Templates (en-IN, hi-IN, bn-IN, ta-IN)"]
    Msg --> Cache["Disk Audio Cache (audio/cache)"]
    Cache -->|Cache Miss| Sarvam["Sarvam AI TTS (bulbul:v3)"]
    Cache -->|Audio Base64| Phone
    Sarvam -->|Audio Base64| Phone
    Msg -->|Offline / No Key| Fallback["Browser Web Speech API / pyttsx3"]

    Phone -->|On-Demand OCR / Describe| OCR["OCRReader (CLAHE + Upscale + Tesseract)"]
    OCR --> Msg
```

## Key Design Choices

1. **Latest-Frame-Only Queue:** On a safety aid, a fresh frame is worth more than a backlog of stale frames. When inference is slower than capture, the WebSocket handler evicts the older queued frame and increments `frames_dropped`.
2. **N-Frame & Aspect-Ratio Filtering:** Suppresses transient 1-frame hallucinations and wide horizontal objects (like hands or books) previously misclassified as `person`.
3. **Scored Priority Engine + Cooldowns:** Announces only the single highest-scoring hazard (`hazard x closeness x approaching x in_path`), enforces a 2s global cooldown and 8s per-track cooldown, while allowing `very close` + `ahead` hazards to interrupt immediately.
4. **Templated Multilingual Audio Cache:** Alerts follow predictable templates (`{object}, {direction}, {distance}`) so common phrases in English, Hindi, Bengali, and Tamil can be cached on disk, reducing TTS latency and API cost.
