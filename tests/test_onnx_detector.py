from pathlib import Path
import sys

import numpy as np

from vision.detector import ObjectDetector


def test_onnx_detector_loads_and_runs_without_pytorch():
    model_path = Path("models/yolo26n.onnx")
    detector = ObjectDetector(model_path=str(model_path), device="cpu", imgsz=416)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    detections = detector.detect(frame, apply_filter=False)

    assert isinstance(detections, list)
    assert "ultralytics" not in sys.modules
