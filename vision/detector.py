"""Model-agnostic YOLO object detector with auto device selection and filtering."""

from pathlib import Path
from typing import Dict, List, Optional

import torch
from ultralytics import YOLO

from app.logging_config import get_logger
from vision.filters import DetectionFilter

logger = get_logger("vision.detector")


def resolve_device(requested: str = "auto") -> str:
    """Resolve inference device safely, falling back to CPU when CUDA is unavailable."""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return requested


class ObjectDetector:
    """Wrapper around Ultralytics YOLO supporting .pt, .onnx, and OpenVINO models."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        threshold_conf: float = 0.45,
        device: str = "auto",
        imgsz: int = 416,
        frame_skip: int = 1,
        detection_filter: Optional[DetectionFilter] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.threshold_conf = threshold_conf
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self.frame_skip = max(1, frame_skip)
        self.detection_filter = detection_filter

        self.frame_count = 0
        self.last_detections: List[Dict] = []

        self.model = YOLO(self.model_path, task="detect")
        self._is_pt_model = Path(self.model_path).suffix.lower() in {".pt", ""}
        if self._is_pt_model:
            try:
                self.model.to(self.device)
            except Exception as exc:
                logger.warning("Failed to move model to %s (%s); using CPU.", self.device, exc)
                self.device = "cpu"
                self.model.to("cpu")

        logger.info(
            "Loaded detector model=%s device=%s imgsz=%d frame_skip=%d",
            self.model_path,
            self.device,
            self.imgsz,
            self.frame_skip,
        )

    def detect_raw(self, frame) -> List[Dict]:
        """Run raw model inference on a BGR frame without temporal filtering."""
        self.frame_count += 1
        if self.frame_skip > 1 and (self.frame_count % self.frame_skip != 0) and self.last_detections:
            return list(self.last_detections)

        predict_kwargs = {
            "imgsz": self.imgsz,
            "conf": self.threshold_conf,
            "verbose": False,
        }
        if self._is_pt_model:
            predict_kwargs["device"] = self.device

        results = self.model(frame, **predict_kwargs)
        detections: List[Dict] = []
        names = getattr(results[0], "names", None) or getattr(self.model, "names", {})

        for box in results[0].boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id)).lower()
            detections.append(
                {
                    "label": label,
                    "bbox": (x1, y1, x2, y2),
                    "confidence": conf,
                }
            )

        self.last_detections = detections
        return detections

    def detect(self, frame, apply_filter: bool = True) -> List[Dict]:
        """Run object detection and apply false-positive filtering if configured."""
        raw = self.detect_raw(frame)
        if apply_filter and self.detection_filter is not None:
            h, w = frame.shape[:2]
            return self.detection_filter.filter_frame(raw, frame_width=w, frame_height=h)
        return [det for det in raw if float(det.get("confidence", 0.0)) >= self.threshold_conf]
