# EchoSight Master Context

```
PROJECT: EchoSight v3 (GitHub: Tanmoy4192/EchoSight). An assistive vision aid for
blind and low-vision users. A phone browser streams 480x360 JPEG frames over a
WebSocket to a FastAPI server. The server runs YOLO (ONNX Runtime), detection
filters, a tracker, pinhole depth, left/ahead/right fusion, and a scored priority
engine, then speaks short templated alerts in en-IN, hi-IN, bn-IN, ta-IN through
Sarvam TTS (disk-cached) with browser speechSynthesis or pyttsx3 as fallback.

NEW IN v3: AI voice assistant (Ask Echo) via POST /api/assist. The user taps Ask
Echo, speaks a question in Hindi (hi-IN) or English (en-IN) about what the camera
sees, and hears a short spoken answer from a free-tier vision model chain
(Google Gemini -> OpenRouter free -> Cloudflare Workers AI) with browser TTS by
default and interruption at any time (Stop button, tap anywhere, spoken stop/ruko/
band karo, new question, or urgent hazard interrupt).

HOSTING: Render free tier. 512 MB RAM, 0.1 CPU, sleeps after 15 minutes idle,
about 1 minute cold start, ephemeral filesystem (files vanish on restart).

HARD RULES:
1. Everything must run free of cost. No paid services.
2. Never store camera frames on disk or in logs. Frames go to the AI provider only
   when the user asks a question and has given consent.
3. API keys live only on the server as environment variables. Never in browser code.
4. Do not slow down or change the existing hazard pipeline. Hazard alerts always
   win over assistant speech.
5. The assistant must never say an area is safe or has no danger.
6. Keep changes small. Do not rewrite whole files. Do not add dependencies without
   asking first.
7. Follow the existing code style, config pattern and test style. Keep tests passing.
```
