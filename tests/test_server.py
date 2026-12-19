import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import EchoSightSettings
from app.pipeline import EchoSightPipeline
from app.server import create_app
from audio.sarvam_tts import SarvamTTSService
from vision.filters import DetectionFilter


class StubDetector:
    model_path = "stub-yolo"
    device = "cpu"
    imgsz = 416

    def __init__(self, det_filter: DetectionFilter) -> None:
        self.det_filter = det_filter

    def detect(self, frame, apply_filter: bool = True):
        raw = [{"label": "chair", "bbox": (180, 60, 300, 320), "confidence": 0.9}]
        if apply_filter:
            h, w = frame.shape[:2]
            return self.det_filter.filter_frame(raw, frame_width=w, frame_height=h)
        return raw


def _make_jpeg_data_url() -> str:
    img = np.zeros((360, 480, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_test_client(tmp_path: Path) -> TestClient:
    cfg = EchoSightSettings()
    cfg.detector.confirmation_frames = 1
    det_filter = DetectionFilter(confirmation_frames=1)
    detector = StubDetector(det_filter)
    tts = SarvamTTSService(api_key=None, cache_dir=str(tmp_path), enable_pyttsx3_fallback=False)
    pipeline = EchoSightPipeline(settings=cfg, detector=detector, tts=tts)
    app = create_app(settings=cfg, pipeline=pipeline)
    return TestClient(app)


def test_http_endpoints(tmp_path: Path):
    client = _build_test_client(tmp_path)

    assert client.get("/").status_code == 200
    assert client.get("/metrics").status_code == 200

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    langs = client.get("/api/languages")
    assert langs.status_code == 200
    codes = {item["code"] for item in langs.json()["languages"]}
    assert {"en-IN", "hi-IN", "bn-IN"}.issubset(codes)

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    assert "avg_latency_ms" in metrics.json()

    cal = client.post(
        "/api/calibrate",
        json={"label": "person", "measured_distance_m": 2.0, "box_height_px": 297.0},
    )
    assert cal.status_code == 200
    assert abs(cal.json()["calibrated_focal_length_px"] - 360.0) < 0.1

    img = np.zeros((360, 480, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    frame_resp = client.post(
        "/api/frame",
        files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
        data={"language": "hi-IN"},
    )
    assert frame_resp.status_code == 200
    assert frame_resp.json()["type"] == "frame_result"


def test_upload_size_limit_and_rate_limit(tmp_path: Path):
    cfg = EchoSightSettings()
    cfg.server.max_upload_bytes = 64
    cfg.server.rate_limit_requests_per_min = 3
    det_filter = DetectionFilter(confirmation_frames=1)
    detector = StubDetector(det_filter)
    tts = SarvamTTSService(api_key=None, cache_dir=str(tmp_path), enable_pyttsx3_fallback=False)
    pipeline = EchoSightPipeline(settings=cfg, detector=detector, tts=tts)
    client = TestClient(create_app(settings=cfg, pipeline=pipeline))

    oversized = b"x" * 200
    resp = client.post("/api/ocr", files={"file": ("big.jpg", oversized, "image/jpeg")})
    assert resp.status_code == 413

    # 3 allowed calls, 4th hits 429
    assert client.get("/api/metrics").status_code == 200
    assert client.get("/api/metrics").status_code == 200
    assert client.get("/api/metrics").status_code == 429


def test_websocket_stream_and_actions(tmp_path: Path):
    client = _build_test_client(tmp_path)
    data_url = _make_jpeg_data_url()

    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"action": "set_language", "language": "hi-IN"})
        ack = ws.receive_json()
        assert ack["type"] == "ack"
        assert ack["language"] == "hi-IN"

        ws.send_json({"action": "frame", "image": data_url, "language": "hi-IN"})
        frame_res = ws.receive_json()
        assert frame_res["type"] == "frame_result"
        assert len(frame_res["detections"]) == 1
        assert frame_res["alert"] is not None
        assert "कुर्सी" in frame_res["alert"]["text"]

        ws.send_json({"action": "describe", "image": data_url, "language": "bn-IN"})
        desc_res = ws.receive_json()
        assert desc_res["type"] == "scene_result"
        assert "চেয়ার" in desc_res["text"]

        ws.send_json({"action": "ocr", "image": data_url, "language": "en-IN"})
        ocr_res = ws.receive_json()
        assert ocr_res["type"] == "ocr_result"


def test_websocket_quiet_mode_and_session_isolation(tmp_path: Path):
    client = _build_test_client(tmp_path)
    data_url = _make_jpeg_data_url()

    with client.websocket_connect("/ws/stream") as ws1:
        ws1.send_json({"action": "set_mode", "mode": "quiet"})
        ack = ws1.receive_json()
        assert ack["type"] == "ack"
        assert ack["mode"] == "quiet"

        ws1.send_json({"action": "frame", "image": data_url, "language": "en-IN"})
        res1 = ws1.receive_json()
        assert res1["type"] == "frame_result"
        assert res1["alert"] is None

        # A second WebSocket session has its own independent mode & cooldowns
        with client.websocket_connect("/ws/stream") as ws2:
            ws2.send_json({"action": "frame", "image": data_url, "language": "en-IN"})
            res2 = ws2.receive_json()
            assert res2["type"] == "frame_result"
            assert res2["alert"] is not None
