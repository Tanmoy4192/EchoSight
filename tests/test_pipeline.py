from pathlib import Path

import numpy as np

from app.config import EchoSightSettings
from app.pipeline import EchoSightPipeline
from audio.sarvam_tts import SarvamTTSService
from vision.filters import DetectionFilter


class StubDetector:
    model_path = "stub-yolo"
    device = "cpu"
    imgsz = 416

    def __init__(self, det_filter: DetectionFilter, items):
        self.det_filter = det_filter
        self.items = items

    def detect(self, frame, apply_filter: bool = True):
        if apply_filter:
            h, w = frame.shape[:2]
            return self.det_filter.filter_frame(self.items, frame_width=w, frame_height=h)
        return list(self.items)


def test_pipeline_end_to_end_and_find_mode(tmp_path: Path):
    cfg = EchoSightSettings()
    cfg.detector.confirmation_frames = 1
    det_filter = DetectionFilter(confirmation_frames=1)
    items = [
        {"label": "chair", "bbox": (180, 120, 300, 320), "confidence": 0.90},
        {"label": "bottle", "bbox": (20, 150, 70, 260), "confidence": 0.85},
    ]
    detector = StubDetector(det_filter, items)
    tts = SarvamTTSService(api_key=None, cache_dir=str(tmp_path), enable_pyttsx3_fallback=False)
    pipe = EchoSightPipeline(settings=cfg, detector=detector, tts=tts)

    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    res1 = pipe.process_frame(frame, language="hi-IN", now=10.0)
    assert res1["type"] == "frame_result"
    assert res1["alert"] is not None
    assert "कुर्सी" in res1["alert"]["text"]
    assert res1["timings"]["total_ms"] >= 0.0

    res_find = pipe.process_frame(frame, language="en-IN", find_target="bottle", now=12.5)
    assert res_find["alert"] is not None
    assert "Found bottle" in res_find["alert"]["text"]

    scene_res = pipe.describe_scene(frame, language="en-IN")
    assert scene_res["type"] == "scene_result"
    assert "chair" in scene_res["text"]

    snap = pipe.metrics_snapshot()
    assert snap["frames_processed"] == 2
    assert snap["alerts_spoken"] == 2
