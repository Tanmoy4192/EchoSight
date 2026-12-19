"""FastAPI + WebSocket server for EchoSight mobile web mode and metrics dashboard."""

import asyncio
import base64
import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.websockets import WebSocketState

from app.assist import AssistService, _RATE_MESSAGES, friendly_message
from app.config import PROJECT_ROOT, EchoSightSettings, load_settings
from app.logging_config import get_logger, setup_logging
from app.pipeline import EchoSightPipeline
from audio.messages import SUPPORTED_LANGUAGES, normalize_language
from vision.decision import normalize_walking_mode
from vision.depth import DEFAULT_KNOWN_HEIGHTS_M, calibrate_focal_length

logger = get_logger("app.server")
WEB_DIR = PROJECT_ROOT / "web"


class SlidingWindowRateLimiter:
    """Simple per-IP sliding-window rate limiter (requests per 60 seconds)."""

    def __init__(self, max_requests_per_min: int = 60) -> None:
        self.max_requests = max(1, max_requests_per_min)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def allow(self, client_ip: str, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        bucket = self._hits[client_ip]
        cutoff = ts - 60.0
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(ts)
        return True


class CalibrationRequest(BaseModel):
    label: str = "person"
    measured_distance_m: float
    box_height_px: float


def _client_ip(request_or_ws: Any) -> str:
    forwarded = request_or_ws.headers.get("x-forwarded-for") if hasattr(request_or_ws, "headers") else None
    if forwarded:
        return forwarded.split(",")[0].strip()
    if getattr(request_or_ws, "client", None) and request_or_ws.client.host:
        return request_or_ws.client.host
    return "unknown"


def _decode_data_url_or_b64(payload: str) -> bytes:
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


def create_app(
    settings: Optional[EchoSightSettings] = None,
    pipeline: Optional[EchoSightPipeline] = None,
    assist_service: Optional[AssistService] = None,
) -> FastAPI:
    """Create and configure the EchoSight FastAPI application."""
    cfg = settings or load_settings()
    setup_logging(cfg.log_level)

    state_holder: Dict[str, Any] = {"pipeline": pipeline, "assist": assist_service}
    http_limiter = SlidingWindowRateLimiter(cfg.server.rate_limit_requests_per_min)
    frame_limiter = SlidingWindowRateLimiter(max(120, cfg.server.max_fps * 60))
    ws_conn_limiter = SlidingWindowRateLimiter(max(10, cfg.server.rate_limit_requests_per_min // 2))

    def get_pipeline() -> EchoSightPipeline:
        if state_holder["pipeline"] is None:
            state_holder["pipeline"] = EchoSightPipeline(settings=cfg)
        return state_holder["pipeline"]

    def get_assist_service() -> AssistService:
        if state_holder["assist"] is None:
            state_holder["assist"] = AssistService(
                settings=cfg,
                tts_service=get_pipeline().tts,
            )
        return state_holder["assist"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(get_pipeline)
        yield

    app = FastAPI(
        title="EchoSight v2",
        description="Real-time assistive computer vision and multilingual audio guidance",
        version="2.0.0",
        lifespan=lifespan,
    )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(WEB_DIR / "index.html"))

    @app.get("/metrics")
    async def metrics_page() -> FileResponse:
        return FileResponse(str(WEB_DIR / "metrics.html"))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        pipe = get_pipeline()
        assist = get_assist_service()
        return JSONResponse(
            {
                "status": "ok",
                "model": getattr(pipe.detector, "model_path", "unknown"),
                "device": getattr(pipe.detector, "device", "unknown"),
                "sarvam_tts_configured": pipe.tts.has_remote_tts,
                "public_demo_cache_only": pipe.tts.cache_only,
                "daily_tts_calls_used": pipe.tts.daily_calls_used,
                "daily_tts_cap": pipe.tts.daily_api_cap,
                "ocr_available": pipe.ocr_reader.is_available,
                "assist_enabled": cfg.assist.enabled,
                "assist_providers": [p.name for p in assist.providers],
            }
        )

    @app.get("/api/languages")
    async def languages() -> JSONResponse:
        return JSONResponse(
            {
                "default": cfg.audio.default_language,
                "languages": [
                    {"code": code, "label": label}
                    for code, label in SUPPORTED_LANGUAGES.items()
                ],
            }
        )

    @app.get("/api/metrics")
    async def metrics_api(request: Request) -> JSONResponse:
        if not http_limiter.allow(_client_ip(request)):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        pipe = get_pipeline()
        snapshot = pipe.metrics_snapshot()
        snapshot["assist"] = get_assist_service().metrics_snapshot()
        return JSONResponse(snapshot)

    @app.post("/api/calibrate")
    async def calibrate_endpoint(request: Request, body: CalibrationRequest) -> JSONResponse:
        if not http_limiter.allow(_client_ip(request)):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        known_h = DEFAULT_KNOWN_HEIGHTS_M.get(body.label.lower(), cfg.depth.default_height_m)
        try:
            fitted_f = calibrate_focal_length(body.measured_distance_m, known_h, body.box_height_px)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(
            {
                "label": body.label.lower(),
                "known_height_m": known_h,
                "calibrated_focal_length_px": round(fitted_f, 2),
            }
        )

    async def _read_bounded_upload(
        file: UploadFile,
        max_bytes: Optional[int] = None,
    ) -> bytes:
        limit = cfg.server.max_upload_bytes if max_bytes is None else max_bytes
        chunks = []
        total = 0
        while True:
            chunk = await file.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds limit of {limit} bytes",
                )
            chunks.append(chunk)
        return b"".join(chunks)

    @app.post("/api/frame")
    async def frame_endpoint(
        request: Request,
        file: UploadFile = File(...),
        language: str = Form("en-IN"),
        find_target: Optional[str] = Form(None),
        mode: Optional[str] = Form(None),
    ) -> JSONResponse:
        if not frame_limiter.allow(_client_ip(request)):
            raise HTTPException(status_code=429, detail="Frame rate limit exceeded")
        data = await _read_bounded_upload(file)
        pipe = get_pipeline()
        t_dec0 = time.perf_counter()
        frame = pipe.decode_jpeg(data)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        if frame is None:
            return JSONResponse({"error": "Invalid image"}, status_code=400)
        result = await asyncio.to_thread(
            pipe.process_frame,
            frame,
            language,
            find_target or None,
            decode_ms,
            None,
            mode,
        )
        return JSONResponse(result)

    @app.post("/api/ocr")
    async def ocr_endpoint(
        request: Request,
        file: UploadFile = File(...),
        language: str = Form("en-IN"),
    ) -> JSONResponse:
        if not http_limiter.allow(_client_ip(request)):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        data = await _read_bounded_upload(file)
        pipe = get_pipeline()
        frame = pipe.decode_jpeg(data)
        if frame is None:
            return JSONResponse({"error": "Invalid image"}, status_code=400)
        result = await asyncio.to_thread(pipe.run_ocr, frame, language)
        return JSONResponse(result)

    @app.post("/api/describe")
    async def describe_endpoint(
        request: Request,
        file: UploadFile = File(...),
        language: str = Form("en-IN"),
    ) -> JSONResponse:
        if not http_limiter.allow(_client_ip(request)):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        data = await _read_bounded_upload(file)
        pipe = get_pipeline()
        frame = pipe.decode_jpeg(data)
        if frame is None:
            return JSONResponse({"error": "Invalid image"}, status_code=400)
        result = await asyncio.to_thread(pipe.describe_scene, frame, language)
        return JSONResponse(result)

    @app.post("/api/assist")
    async def assist_endpoint(
        request: Request,
        image: UploadFile = File(...),
        question: str = Form(...),
        language: str = Form("en-IN"),
        question_id: str = Form("q-0"),
        detections: Optional[str] = Form(None),
    ) -> JSONResponse:
        client_ip = _client_ip(request)
        if not http_limiter.allow(client_ip):
            msg = friendly_message(_RATE_MESSAGES, language)
            return JSONResponse(
                {"error": "rate_limit_exceeded", "detail": msg, "message": msg, "question_id": question_id},
                status_code=429,
            )

        t_up0 = time.perf_counter()
        image_bytes = await _read_bounded_upload(image, max_bytes=cfg.assist.max_image_bytes)
        upload_ms = (time.perf_counter() - t_up0) * 1000.0

        pipe = get_pipeline()
        fps_now = pipe.metrics.snapshot().get("fps", 0.0)
        assist = get_assist_service()
        result = await assist.handle_assist(
            image_bytes=image_bytes,
            content_type=image.content_type,
            question=question,
            language=language,
            question_id=question_id,
            detections_raw=detections,
            client_ip=client_ip,
            upload_ms=upload_ms,
            fps_snapshot=fps_now,
            is_disconnected=request.is_disconnected,
        )
        status_code = result.pop("_status_code", 200)
        return JSONResponse(result, status_code=status_code)

    @app.websocket("/ws/stream")
    async def websocket_stream(websocket: WebSocket) -> None:
        client_ip = _client_ip(websocket)
        if not ws_conn_limiter.allow(client_ip):
            await websocket.close(code=1008, reason="Rate limit exceeded")
            return

        await websocket.accept()
        pipe = get_pipeline().clone_for_session()
        logger.info("WebSocket client connected (%s).", client_ip)

        latest_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        closed_event = asyncio.Event()
        session_state: Dict[str, Any] = {
            "language": cfg.audio.default_language,
            "find_target": None,
            "mode": cfg.decision.walking_mode,
            "latest_frame": None,
        }

        async def safe_send_json(data: Dict[str, Any]) -> bool:
            if closed_event.is_set() or websocket.client_state != WebSocketState.CONNECTED:
                return False
            try:
                await websocket.send_json(data)
                return True
            except (WebSocketDisconnect, RuntimeError):
                closed_event.set()
                return False

        async def worker() -> None:
            while not closed_event.is_set():
                item = await latest_queue.get()
                if item is None or closed_event.is_set():
                    break
                frame_bytes, lang, find_target, mode = item
                t_dec0 = time.perf_counter()
                frame = pipe.decode_jpeg(frame_bytes)
                decode_ms = (time.perf_counter() - t_dec0) * 1000.0
                if frame is None or closed_event.is_set():
                    continue
                session_state["latest_frame"] = frame
                result = await asyncio.to_thread(
                    pipe.process_frame,
                    frame,
                    lang,
                    find_target,
                    decode_ms,
                    None,
                    mode,
                )
                if not await safe_send_json(result):
                    break

        worker_task = asyncio.create_task(worker())

        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                frame_bytes: Optional[bytes] = None
                if message.get("bytes") is not None:
                    frame_bytes = message["bytes"]
                elif message.get("text") is not None:
                    if len(message["text"]) > cfg.server.max_upload_bytes * 2:
                        await safe_send_json({"type": "error", "message": "Payload too large."})
                        continue
                    payload = json.loads(message["text"])
                    action = payload.get("action", "frame")

                    if "language" in payload:
                        session_state["language"] = normalize_language(payload["language"])
                    if "find_target" in payload:
                        session_state["find_target"] = payload["find_target"] or None
                    if "mode" in payload:
                        session_state["mode"] = normalize_walking_mode(payload["mode"])

                    if action == "set_language":
                        await safe_send_json(
                            {"type": "ack", "language": session_state["language"]}
                        )
                        continue
                    if action == "set_mode":
                        await safe_send_json(
                            {"type": "ack", "mode": session_state["mode"]}
                        )
                        continue
                    if action == "find":
                        session_state["find_target"] = payload.get("target") or None
                        await safe_send_json(
                            {"type": "ack", "find_target": session_state["find_target"]}
                        )
                        continue
                    if action == "ocr":
                        target_frame = None
                        if payload.get("image"):
                            target_frame = pipe.decode_jpeg(_decode_data_url_or_b64(payload["image"]))
                        elif session_state["latest_frame"] is not None:
                            target_frame = session_state["latest_frame"]
                        if target_frame is None:
                            await safe_send_json({"type": "error", "message": "No frame available for OCR."})
                        else:
                            ocr_res = await asyncio.to_thread(
                                pipe.run_ocr, target_frame, session_state["language"]
                            )
                            await safe_send_json(ocr_res)
                        continue
                    if action == "describe":
                        target_frame = None
                        if payload.get("image"):
                            target_frame = pipe.decode_jpeg(_decode_data_url_or_b64(payload["image"]))
                        elif session_state["latest_frame"] is not None:
                            target_frame = session_state["latest_frame"]
                        if target_frame is None:
                            await safe_send_json({"type": "error", "message": "No frame available."})
                        else:
                            scene_res = await asyncio.to_thread(
                                pipe.describe_scene, target_frame, session_state["language"]
                            )
                            await safe_send_json(scene_res)
                        continue

                    if payload.get("image"):
                        frame_bytes = _decode_data_url_or_b64(payload["image"])

                if frame_bytes is not None:
                    if len(frame_bytes) > cfg.server.max_upload_bytes:
                        await safe_send_json({"type": "error", "message": "Frame exceeds size limit."})
                        continue
                    if latest_queue.full():
                        try:
                            latest_queue.get_nowait()
                            pipe.metrics.record_drop()
                        except asyncio.QueueEmpty:
                            pass
                    await latest_queue.put(
                        (
                            frame_bytes,
                            session_state["language"],
                            session_state["find_target"],
                            session_state["mode"],
                        )
                    )

        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected (%s).", client_ip)
        except Exception as exc:
            logger.error("WebSocket error: %s", exc)
        finally:
            closed_event.set()
            if latest_queue.full():
                try:
                    latest_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await latest_queue.put(None)
            await worker_task

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = load_settings()
    uvicorn.run(
        "app.server:app",
        host=cfg.server.host,
        port=cfg.server.port,
        reload=False,
    )
