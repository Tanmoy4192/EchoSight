# EchoSight v3

[![EchoSight CI](https://github.com/Tanmoy4192/EchoSight/actions/workflows/ci.yml/badge.svg)](https://github.com/Tanmoy4192/EchoSight/actions/workflows/ci.yml)

**A real-time assistive computer vision, multilingual audio guidance, and free-tier AI voice assistant system — accessible from any phone browser or local webcam.**

EchoSight tells a visually impaired user **what** obstacle is in front of them, **where** it is (`left`, `ahead`, `right`), and **how close** it is (`very close`, `near`, `far`), spoken in their own language with on-demand **Ask Echo** AI Q&A (`en-IN` and `hi-IN`), text reading (OCR), scene description, voice commands, and haptic alerts.

> [!IMPORTANT]
> **Safety & Privacy Notice:** EchoSight is an assistive vision aid built for research and demonstration — it is **never** a replacement for a white cane, guide dog, or human caregiver. Camera frames are processed strictly in memory and are **never saved to disk or logged**. When you use **Ask Echo**, you are shown an explicit consent notice before your first question: one still photo and your spoken question are sent to a third-party AI provider (free-tier providers such as Google AI Studio / OpenRouter / Cloudflare may use submitted data to improve their products).

---

## Table of Contents

1. [Problem & Goal](#problem--goal)
2. [Key Features](#key-features)
3. [System Architecture & Pipeline](#system-architecture--pipeline)
4. [Key Engineering Decisions](#key-engineering-decisions)
5. [Quick Start & Public Demo Protection](#quick-start--public-demo-protection)
6. [Phone Testing over HTTPS](#phone-testing-over-https)
7. [API, WebSocket & Configuration Reference](#api-websocket--configuration-reference)
8. [Benchmarks & Evaluation](#benchmarks--evaluation)
9. [India-Specific Hazard Training Plan (`training/`)](#india-specific-hazard-training-plan-training)
10. [Testing & CI](#testing--ci)
11. [Repository Structure](#repository-structure)
12. [Limitations](#limitations)
13. [Author](#author)

---

## Problem & Goal

Navigating indoor and outdoor spaces without sight requires timely, spatially grounded obstacle awareness without cognitive overload. Naive frame-by-frame object detectors suffer from three practical failures:
- **Alert fatigue:** repeating the same stationary object every frame.
- **Stale queue lag:** buffering frames faster than inference can run, causing delayed warnings.
- **False alarms:** transient single-frame hallucinations or close-up hands/books misclassified as `person`.

EchoSight v2 solves these with a **latest-frame-only WebSocket queue**, **geometric + N-frame temporal filtering**, **IoU object tracking**, **latency-aware calibrated distance thresholds**, and a **cooldown-gated scored priority engine** speaking through a **cached multilingual TTS pipeline**.

---

## Key Features

- **Two Operating Modes Sharing One Core ([`app/pipeline.py`](app/pipeline.py)):**
  - **Phone Web Mode ([`app/server.py`](app/server.py)):** FastAPI + WebSocket server streaming `480×360` JPEG frames from a mobile browser with a high-contrast, TalkBack/VoiceOver-friendly UI (`web/`).
  - **Local Desktop Mode ([`main.py`](main.py)):** Runs on a local webcam or video file (`SPACE` for OCR, `D` to describe the scene, `Q` to quit).
- **Multilingual Indian-Language Voice ([`audio/sarvam_tts.py`](audio/sarvam_tts.py), [`audio/messages.py`](audio/messages.py)):**
  - Templated alerts in **English (`en-IN`)**, **Hindi (`hi-IN`)**, **Bengali (`bn-IN`)**, and **Tamil (`ta-IN`)** via Sarvam AI TTS (`bulbul:v3` default; `bulbul:v4-flash` supported via config).
  - Persistent SHA-256 disk audio cache (`audio/cache/<lang>/`) for templated phrases, plus a daily API call cap and `public_demo_cache_only` mode.
  - Automatic offline/cap fallback to the browser **Web Speech API (`speechSynthesis`)** in Web Mode and **`pyttsx3`** in Local Mode.
- **Ask Echo AI Voice Assistant (`POST /api/assist`, `web/assist.js`, `app/assist.py`):**
  - Tap **Ask Echo** and ask a question in **English (`en-IN`)** or **Hindi (`hi-IN`, Devanagari)** about a product label, medicine label, surroundings, or nearby hazards.
  - Captures a fresh high-resolution still (up to `1280 px` on the long side, JPEG) and sends it with sanitized nearby detections to a **100% free-tier vision AI chain**: **Google Gemini** (`GEMINI_API_KEY`) → **OpenRouter free** (`OPENROUTER_API_KEY`) → optional **Cloudflare Workers AI** (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`).
  - **Always Interruptible:** Big **Stop Echo** button, tap anywhere while speaking, spoken `"stop"` / `"ruko"` / `"band karo"`, asking a new question, or any urgent hazard alert immediately stops speech and cancels the in-flight request.
  - **Safety Output Guard:** Never says an area is `"safe"`, `"clear"`, or `"no danger"`; strips markdown; handles `RETAKE:` blur/dark prompts; warns users to consult a pharmacist/trusted person for medicines; treats text in photos and detections as untrusted data.
  - **Browser Speech by Default:** Assistant answers are read aloud via browser `speechSynthesis` at zero cost (optional Sarvam TTS behind `assist.use_sarvam_for_answers: false` under the daily TTS cap).
- **Usability & Accessibility (`web/`):**
  - **Voice Commands:** Speak `"read text"`, `"describe"`, `"find chair"`, `"hindi"`, `"bengali"`, `"tamil"`, or `"stop"` using Web Speech Recognition.
  - **Haptic Vibration:** Uses `navigator.vibrate()` (`[180, 70, 180]` for urgent hazards, `[80]` for standard alerts) on supported mobile browsers.
- **False-Detection Suppression ([`vision/filters.py`](vision/filters.py)):**
  - Class-specific confidence thresholds (`person: 0.58`), minimum pixel dimensions/area ratio (`0.008`), aspect-ratio bounds (`person` height/width in `[0.85, 5.0]`), and N-frame consecutive confirmation (`confirmation_frames: 2`).
- **IoU Tracking & Scored Priority Engine ([`vision/tracker.py`](vision/tracker.py), [`vision/decision.py`](vision/decision.py)):**
  - Stable `track_id`s with bounding-box growth detection (`approaching` when `area_growth >= 1.12`).
  - Speaks only the top-scoring item (`hazard_weight × closeness × approaching × in_path`) with `2.0s` global / `8.0s` per-object cooldowns and immediate interrupt for `very close` + `ahead` hazards.
- **Latency-Aware Pinhole Distance ([`vision/depth.py`](vision/depth.py)):**
  - Computes distance in metres (`d = real_height_m × focal_length_px / box_height_px`) with per-track smoothing.
  - Alert threshold scales with walking speed (`1.3 m/s`) × `(measured_latency + reaction_time)` and shifts earlier by `0.7 m` for approaching objects.
- **Public-Demo Cost & Abuse Protection ([`app/server.py`](app/server.py)):**
  - Per-IP sliding-window rate limiting (`60 req/min`), `2 MB` upload cap on `/api/ocr` & `/api/describe`, daily Sarvam TTS cap (`250/day`), and `public_demo_cache_only` toggle.
- **Live Telemetry Dashboard (`/metrics`):**
  - Rolling FPS, dropped frames, per-stage latency breakdown, class counts, filter rejections, and daily TTS quota usage.

---

## System Architecture & Pipeline

```mermaid
flowchart LR
    Phone["Phone Browser (480x360 JPEG, ~7 fps)"] -->|WS /ws/stream| Queue["Latest-Frame-Only Queue (maxsize=1, drop stale)"]
    Webcam["Local Webcam / Video (main.py)"] --> Core
    Queue --> Core["Shared Pipeline (app/pipeline.py)"]

    subgraph Core
        Det["ObjectDetector (YOLOv8n / YOLO26n / ONNX)"] --> Filt["DetectionFilter (conf, size, aspect ratio, N-frame)"]
        Filt --> Trk["SimpleTracker (IoU IDs + approaching)"]
        Trk --> Fus["Fusion (left / ahead / right)"]
        Trk --> Dep["DepthEstimator (calibrated pinhole + latency-aware threshold)"]
        Fus --> Dec["DecisionEngine (scored priority + cooldowns)"]
        Dep --> Dec
    end

    Dec -->|Top Alert| Msg["Multilingual Templates (en-IN, hi-IN, bn-IN, ta-IN)"]
    Msg --> Cache["Disk Audio Cache + Daily TTS Cap"]
    Cache -->|Allowed & Miss| Sarvam["Sarvam AI TTS"]
    Cache -->|Base64 Audio| Phone
    Sarvam -->|Base64 Audio| Phone
    Msg -->|Offline / Cache-Only / Cap| Fallback["Web Speech API / pyttsx3"]

    Phone -->|On-Demand OCR / Describe| OCR["OCRReader (Upscale + CLAHE + Tesseract)"]
    OCR --> Msg
```

---

## Key Engineering Decisions

| Decision | Why It Was Chosen |
| --- | --- |
| **Latest-frame-only queue** | For a mobility aid, reacting to a stale queued frame is unsafe; dropping older frames keeps end-to-end latency bounded. |
| **Latency-aware alert distance** | At ~1.3 m/s walking pace, a fixed 1.5 m warning minus ~1 s system latency leaves too little time to stop. Alert distance is set from `walking_speed × (latency + reaction_time)` plus an extra `0.7 m` lead for approaching objects. |
| **Aspect-ratio + N-frame confirmation** | Suppresses hands/books misclassified as `person` and 1-frame hallucinations without retraining COCO weights. |
| **Per-track depth smoothing** | Prevents distant small objects (`bottle`) from polluting the smoothing buffer of close objects (`person`). |
| **Daily TTS cap + cache-only mode** | Protects Sarvam API credits on public demo links by serving pre-cached WAV audio and falling back to browser SpeechSynthesis on misses. |
| **Disconnect-safe WebSocket worker** | Prevents ASGI `RuntimeError` when a user closes the camera or navigates to `/metrics` mid-inference. |

---

## Quick Start & Public Demo Protection

### 1. Install & Configure

```bash
git clone https://github.com/Tanmoy4192/EchoSight.git
cd EchoSight
pip install -r requirements.txt
```

Create `.env` (gitignored) for Sarvam AI TTS and free-tier AI assistant providers (keys live only on the server):

```env
# Optional: Sarvam AI TTS for cached alert phrases
SARVAM_API_KEY=your_sarvam_api_key_here

# Primary free-tier vision AI (Google AI Studio)
GEMINI_API_KEY=your_gemini_api_key_here

# Optional free fallbacks
OPENROUTER_API_KEY=your_openrouter_api_key_here
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
```

*(Optional)* Pre-warm the phrase cache so common alerts play with zero API latency:

```bash
python -m audio.sarvam_tts --prewarm en-IN hi-IN bn-IN
```

### 2. Run Web Mode

```bash
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

When sharing a **public demo link**, enable cache-only mode so visitors cannot exhaust your Sarvam TTS credits:

```bash
# PowerShell
$env:ECHOSIGHT_SERVER__PUBLIC_DEMO_CACHE_ONLY="true"
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

### 3. Run Local Desktop Mode & Docker

```bash
# Desktop webcam or video file
python main.py --source 0

# Docker (ultra-lean ONNX Runtime image, ~97 MB RAM at idle)
docker build -t echosight:v2 .
docker run --rm -p 8000:8000 --env-file .env echosight:v2
```

### 4. Free Always-On Cloud Deploy (Render Free Tier — 512 MB RAM, No Card)

Because EchoSight v2 runs `models/yolo26n.onnx` directly via `onnxruntime` (with zero PyTorch/Ultralytics runtime overhead), it fits inside a **512 MB free-tier container** with full WebSocket (`wss://`) support:

1. On **Render** (`https://dashboard.render.com`), click **New → Blueprint** (or **New → Web Service**) and connect `Tanmoy4192/EchoSight` (uses [`render.yaml`](render.yaml) + [`Dockerfile`](Dockerfile)).
2. Set environment variables in the Render dashboard (values never go in git):
   - `GEMINI_API_KEY` (primary free vision model via Google AI Studio)
   - `OPENROUTER_API_KEY` (optional free fallback)
   - `CLOUDFLARE_API_TOKEN` & `CLOUDFLARE_ACCOUNT_ID` (optional fallback when `ECHOSIGHT_ASSIST__CLOUDFLARE_ENABLED=true`)
   - `SARVAM_API_KEY` (and optionally `ECHOSIGHT_SERVER__PUBLIC_DEMO_CACHE_ONLY=true` if sharing publicly)
   - `ECHOSIGHT_ASSIST__DAILY_CAP_GLOBAL=100` and `ECHOSIGHT_ASSIST__DAILY_CAP_PER_IP=10` (defaults in `config.yaml`)
3. To keep Render's free instance awake 24/7, set a GitHub repository variable `ECHOSIGHT_HEALTH_URL=https://<your-app>.onrender.com/api/health` so [`.github/workflows/keepalive.yml`](.github/workflows/keepalive.yml) pings `/api/health` every 14 minutes (or use UptimeRobot). Note that Render free containers still have ~1 minute cold start after idle sleep and an ephemeral filesystem (see [`MEASURE.md`](MEASURE.md) for pre-warming and committing cached alert audio).

---

## Phone Testing over HTTPS

Mobile browsers block camera access (`getUserMedia`) on non-HTTPS LAN URLs (`http://192.168.x.x:8000`). To test on a phone:

1. Start `uvicorn app.server:app --host 0.0.0.0 --port 8000`.
2. Expose port `8000` over HTTPS (`cloudflared tunnel --url http://localhost:8000` or `ngrok http 8000`).
3. Open the `https://...` URL on your phone and tap **Start Camera**.

---

## API, WebSocket & Configuration Reference

| Endpoint / Protocol | Purpose |
| --- | --- |
| `GET /` & `GET /metrics` | Mobile web app and live telemetry dashboard |
| `GET /api/health` | Active model, device, Sarvam key / cache-only status, daily TTS quota, OCR availability |
| `GET /api/metrics` | Rolling FPS, dropped frames, stage latencies, class counts, filter rejections |
| `POST /api/calibrate` | Computes calibrated `focal_length_px` from `{label, measured_distance_m, box_height_px}` |
| `POST /api/ocr` & `POST /api/describe` | One-shot OCR and scene description (capped at `2 MB` upload, rate-limited per IP) |
| `POST /api/assist` | AI voice assistant Q&A (`image`, `question`, `language` `en-IN`/`hi-IN`, `question_id`, sanitized `detections`), concurrency-capped (`max_concurrent: 2`) and daily-capped (`100/day` global, `10/day` per IP) |
| `WS /ws/stream` | Latest-frame-only frame streaming + `set_language`, `find`, `ocr`, `describe` actions |

All thresholds, class weights, depth parameters, rate limits, and TTS caps are configurable via [`config.yaml`](config.yaml) or `ECHOSIGHT_<SECTION>__<KEY>` env vars (defined in [`app/config.py`](app/config.py)).

---

## Benchmarks & Evaluation

### 1. Real Hardware Model Benchmark (`YOLOv8n` vs `YOLO26n`, Measured Locally)

Measured on this machine (`NVIDIA GeForce RTX 4050 Laptop GPU` and host `CPU`) at `imgsz=416` using [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py) ([`benchmark_models.json`](benchmarks/results/benchmark_models.json), [`benchmark_cpu.json`](benchmarks/results/benchmark_cpu.json)):

| Model | Device | Image Size | Mean Latency (ms) | p95 Latency (ms) | Throughput (FPS) |
| --- | --- | --- | --- | --- | --- |
| `models/yolo26n.onnx` (ONNX Runtime, default) | CPU | 416 | 24.36 | 27.22 | 41.04 |
| `yolo26n.pt` (PyTorch) | CPU | 416 | 30.48 | 33.74 | 32.81 |
| `yolov8n.pt` (PyTorch) | CPU | 416 | 32.27 | 38.84 | 30.98 |
| `yolov8n.pt` (PyTorch) | CUDA (RTX 4050) | 416 | 14.95 | 26.52 | 66.89 |
| `yolo26n.pt` (PyTorch) | CUDA (RTX 4050) | 416 | 15.19 | 20.28 | 65.82 |

### 2. Synthetic Logic Stress Test *(Not Real-World Accuracy)*

Measured via [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py) on a 180-frame (`18s` @ `10 fps`) **synthetic** sequence constructed to verify filtering, tracking, and cooldown logic (horizontal hand/book boxes, 1-frame flickers, and steady objects):

| Configuration | Logic Latency (ms/frame) | Synthetic False Alarms / min | Synthetic Repeats / min |
| --- | --- | --- | --- |
| Baseline (unfiltered, stateless) | 0.003 | 90.0 | 426.7 |
| + Filtering (aspect-ratio + N-frame confirm) | 0.006 | 0.0 *(15 aspect-ratio + 14 flicker rejections)* | — |
| + Tracker & Scored Priority Engine | 0.026 | 0.0 | 0.0 *(3 unique alerts emitted)* |

### 3. Real-World Field Measurements *(Pending Field Capture)*

| Measurement | Status | How to Record |
| --- | --- | --- |
| 5-video benchmark (hallway, outdoor, crowd, low light, text) | Pending video capture | `python -m benchmarks.run_benchmark --models yolov8n.pt yolo26n.pt` |
| Phone tape-measure depth error at 1, 2, 3, and 4 m | Pending phone calibration | `POST /api/calibrate` + `python -m benchmarks.calibrate_depth --input <file.json>` |
| End-to-end phone camera-to-audio latency (Wi-Fi & tunnel) | Pending phone test | Live `/metrics` page + client timing |
| Visually impaired user feedback (2–3 users) | Not yet user-tested | Document candid comments after testing |
| AI assistant 30+ real-photo evaluation (`en-IN` & `hi-IN`) | Pending local real photos (`5` synthetic mock dry-run cases verified) | `python -m benchmarks.assist_eval --cases <your_cases.json>` |
| Render `/metrics` baseline vs. during assistant call | Pending Render capture | Follow [`MEASURE.md`](MEASURE.md) |

---

## India-Specific Hazard Training Plan (`training/`)

> [!NOTE]
> The dataset splitter, training script, and evaluation scripts are implemented, **but no custom dataset has been collected or trained yet** — current detection uses pretrained COCO weights (`yolov8n.pt` / `yolo26n.pt`).

[`training/data.yaml`](training/data.yaml) targets **5 focused, visually distinct classes**: `stairs`, `pothole`, `speed_breaker`, `auto_rickshaw`, and `cow`.

1. **Location-Grouped Split (No Street Leakage):**
   ```bash
   python -m training.split_dataset --raw-images path/to/images --raw-labels path/to/labels --output training/dataset
   ```
2. **Fine-Tune & Export ONNX:**
   ```bash
   python -m training.train --weights yolo26n.pt --data training/data.yaml --epochs 60 --imgsz 416
   ```
3. **Evaluate Pretrained vs. Fine-Tuned (`mAP50` & Per-Class Recall):**
   ```bash
   python -m training.eval --pretrained yolo26n.pt --finetuned training/runs/echosight_hazards/weights/best.pt
   ```

---

## Testing & CI

```bash
pytest -v
```

Automated tests in [`tests/`](tests/) cover spatial fusion, latency-aware & per-track depth, false-detection filters, IoU tracking, priority scoring & cooldowns, multilingual templates, Sarvam TTS caching/daily caps, FastAPI rate/size limits, WebSocket streaming, and zero-leakage dataset splitting, enforced via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Repository Structure

```
EchoSight/
├── main.py                     # Local desktop mode (webcam / video file)
├── config.yaml                 # Runtime thresholds, walking-speed depth, rate & TTS caps
├── pyproject.toml              # Project metadata & pytest configuration
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Production container (Python 3.10-slim + Tesseract)
├── app/
│   ├── assist.py               # AI voice assistant orchestration, quota, output guard & metrics
│   ├── config.py               # Pydantic settings + .env & YAML loader
│   ├── logging_config.py       # Structured stdout logging
│   ├── pipeline.py             # Shared vision, tracking, depth, priority, OCR, TTS & telemetry
│   ├── providers/              # Free vision AI providers (Gemini, OpenRouter, Cloudflare, Mock)
│   └── server.py               # FastAPI + WebSocket server, /api/assist, rate/upload guards
├── audio/
│   ├── messages.py             # Multilingual templates (en-IN, hi-IN, bn-IN, ta-IN)
│   ├── sarvam_tts.py           # Sarvam AI TTS + disk phrase cache + daily cap + prewarm CLI
│   └── speaker.py              # Offline pyttsx3 fallback for local mode
├── ocr/
│   └── ocr_reader.py           # Upscaling + CLAHE preprocessing + Tesseract OCR
├── vision/
│   ├── camera.py               # Cross-platform webcam & video file capture
│   ├── detector.py             # Model-agnostic YOLO loader (.pt / .onnx / OpenVINO)
│   ├── filters.py              # Confidence, size, aspect-ratio & N-frame filters
│   ├── tracker.py              # IoU multi-object tracker + approaching detector
│   ├── depth.py                # Per-class pinhole depth + latency-aware thresholds
│   ├── fusion.py               # Left / ahead / right zone classification
│   ├── risk_fusion.py          # Directional risk scoring helper
│   ├── navigation.py           # Center-path clearance advisor
│   ├── scene.py                # Human-readable alert & full-scene phrasing
│   └── decision.py             # Scored priority engine + cooldowns + emergency interrupt
├── web/
│   ├── index.html              # Accessible mobile UI (Ask Echo, Stop, consent modal, OCR, describe)
│   ├── metrics.html            # Live FPS, stage latency & AI assistant dashboard
│   ├── app.js                  # Camera capture, WebSocket, haptics, speech & voice commands
│   ├── assist.js               # Ask Echo state machine, question IDs, consent & interruptions
│   ├── capture.js              # High-res still capture (max 1280px JPEG)
│   ├── speech.js               # Web Speech Recognition & Synthesis wrappers + earcons
│   └── styles.css              # High-contrast accessible dark theme
├── training/                   # 5-class data.yaml, location split, YOLO train & eval scripts
├── benchmarks/                 # Logic, model, calibration & assist_eval scripts + reports
├── tests/                      # Automated pytest suite
├── docs/                       # Architecture diagram
└── .github/workflows/ci.yml    # Automated CI workflow
```

---

## Limitations

- **Unverified Real-World Accuracy:** Current detection and logic benchmarks do not yet include held-out real-world street video recall or tape-measure distance error from a phone camera.
- **Focal Length Calibration:** Default `focal_length_px: 360.0` is a 360p reference estimate; real phone lenses vary and must be calibrated via `POST /api/calibrate` before relying on metre estimates.
- **Monocular Depth Constraints:** Pinhole bounding-box height degrades when objects are occluded, tilted, or vary from typical class heights.
- **India-Hazard Model Pending:** Custom street hazards (`stairs`, `pothole`, `speed_breaker`, `auto_rickshaw`, `cow`) require collecting and training a dataset before they can be detected.
- **Environmental & OCR Limits:** Low light, motion blur, and dense crowds degrade tracking; OCR requires reasonably steady framing and `tesseract-ocr`.
- **No User Testing Yet:** Not yet tested with visually impaired users.
- **Browser Speech Differences:** `SpeechRecognition` and `hi-IN` `speechSynthesis` voices depend on phone browser/OS support (Android Chrome has full Web Speech support; some browsers lack Hindi TTS voices or voice input, in which case Ask Echo falls back to a text input box and notifies the user once).
- **Free-Tier Quotas & Latency:** Free vision APIs enforce RPM/RPD caps and may use submitted prompts/images for product improvement; when all providers are exhausted or rate-limited, Ask Echo speaks a busy message while local hazard detection continues unaffected.

---

## Author

**Tanmoy Samanta**
