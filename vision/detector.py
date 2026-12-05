"""Lightweight model-agnostic YOLO detector supporting ONNX Runtime and optional PyTorch."""

import ast
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.logging_config import get_logger
from vision.filters import DetectionFilter

logger = get_logger("vision.detector")

DEFAULT_ONNX_URLS: Dict[str, str] = {
    "yolo26n.onnx": "https://huggingface.co/Tanmoy4192/echosight-onnx/resolve/main/yolo26n.onnx",
}


def ensure_onnx_model(model_path: str) -> Path:
    """Download default ONNX weights if missing locally."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path
    url = DEFAULT_ONNX_URLS.get(path.name)
    if not url:
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading lightweight ONNX weights from %s -> %s", url, path)
    urllib.request.urlretrieve(url, str(path))
    return path

COCO_NAMES: Dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench", 14: "bird",
    15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle",
    40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon",
    45: "bowl", 46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
    50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut",
    55: "cake", 56: "chair", 57: "couch", 58: "potted plant", 59: "bed",
    60: "dining table", 61: "toilet", 62: "tv", 63: "laptop", 64: "mouse",
    65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave", 69: "oven",
    70: "toaster", 71: "sink", 72: "refrigerator", 73: "book", 74: "clock",
    75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}


def resolve_device(requested: str = "auto") -> str:
    """Resolve inference device safely without requiring PyTorch."""
    if requested == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    if requested.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return requested
        except ImportError:
            pass
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return requested
        except ImportError:
            pass
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"

    return requested


def _letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad image while keeping aspect ratio (matching Ultralytics preprocessing)."""
    h, w = image.shape[:2]
    target_h, target_w = new_shape
    ratio = min(target_w / w, target_h / h)
    unpad_w, unpad_h = int(round(w * ratio)), int(round(h * ratio))
    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (w, h) != (unpad_w, unpad_h):
        image = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (dw, dh)


class OnnxBackend:
    """Zero-PyTorch ONNX Runtime inference backend for YOLO26n and YOLOv8n models."""

    def __init__(self, model_path: str, imgsz: int = 416, device: str = "cpu") -> None:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name

        # Use static export dimensions if the ONNX graph has fixed H/W
        in_shape = self.input_meta.shape
        if (
            len(in_shape) == 4
            and isinstance(in_shape[2], int)
            and isinstance(in_shape[3], int)
        ):
            self.input_h, self.input_w = int(in_shape[2]), int(in_shape[3])
        else:
            self.input_h = self.input_w = imgsz

        self.names = dict(COCO_NAMES)
        meta_map = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta_map:
            try:
                parsed = ast.literal_eval(meta_map["names"])
                if isinstance(parsed, dict):
                    self.names = {int(k): str(v).lower() for k, v in parsed.items()}
            except Exception:
                pass

    def infer(self, frame_bgr: np.ndarray, conf_thresh: float) -> List[Dict[str, Any]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, ratio, (dw, dh) = _letterbox(frame_bgr, (self.input_h, self.input_w))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        blob = blob[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        preds = outputs[0]
        if preds.ndim == 3:
            preds = preds[0]

        detections: List[Dict[str, Any]] = []

        # Case 1: End-to-end NMS-free YOLO26 output -> shape (N, 6): [x1, y1, x2, y2, conf, cls]
        if preds.ndim == 2 and preds.shape[1] == 6:
            for x1, y1, x2, y2, conf, cls_id in preds:
                score = float(conf)
                if score < conf_thresh:
                    continue
                bx1 = int(max(0, min(orig_w, round((float(x1) - dw) / ratio))))
                by1 = int(max(0, min(orig_h, round((float(y1) - dh) / ratio))))
                bx2 = int(max(0, min(orig_w, round((float(x2) - dw) / ratio))))
                by2 = int(max(0, min(orig_h, round((float(y2) - dh) / ratio))))
                if bx2 <= bx1 or by2 <= by1:
                    continue
                cid = int(cls_id)
                detections.append(
                    {
                        "label": self.names.get(cid, str(cid)).lower(),
                        "bbox": (bx1, by1, bx2, by2),
                        "confidence": score,
                    }
                )
            return detections

        # Case 2: Classic YOLOv8/YOLO11 output -> shape (4+C, N)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.ndim == 2 and preds.shape[1] > 4:
            boxes_xywh = preds[:, :4]
            class_scores = preds[:, 4:]
            cls_ids = np.argmax(class_scores, axis=1)
            confs = class_scores[np.arange(len(preds)), cls_ids]
            mask = confs >= conf_thresh
            if not np.any(mask):
                return []

            boxes_xywh = boxes_xywh[mask]
            confs = confs[mask]
            cls_ids = cls_ids[mask]

            # Convert center xywh -> top-left xywh for cv2.dnn.NMSBoxes
            nms_boxes = []
            for cx, cy, bw, bh in boxes_xywh:
                x1 = float(cx - bw / 2.0)
                y1 = float(cy - bh / 2.0)
                nms_boxes.append([x1, y1, float(bw), float(bh)])

            indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), conf_thresh, 0.45)
            if len(indices) == 0:
                return []

            for idx in np.array(indices).flatten():
                x1, y1, bw, bh = nms_boxes[idx]
                x2, y2 = x1 + bw, y1 + bh
                bx1 = int(max(0, min(orig_w, round((x1 - dw) / ratio))))
                by1 = int(max(0, min(orig_h, round((y1 - dh) / ratio))))
                bx2 = int(max(0, min(orig_w, round((x2 - dw) / ratio))))
                by2 = int(max(0, min(orig_h, round((y2 - dh) / ratio))))
                if bx2 <= bx1 or by2 <= by1:
                    continue
                cid = int(cls_ids[idx])
                detections.append(
                    {
                        "label": self.names.get(cid, str(cid)).lower(),
                        "bbox": (bx1, by1, bx2, by2),
                        "confidence": float(confs[idx]),
                    }
                )

        return detections


class ObjectDetector:
    """Model-agnostic detector: uses lightweight ONNX Runtime for .onnx, Ultralytics for .pt."""

    def __init__(
        self,
        model_path: str = "models/yolo26n.onnx",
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
        self._onnx_backend: Optional[OnnxBackend] = None
        self.model: Any = None
        self._is_pt_model = False

        suffix = Path(self.model_path).suffix.lower()
        if suffix == ".onnx":
            resolved_path = str(ensure_onnx_model(self.model_path))
            self._onnx_backend = OnnxBackend(resolved_path, imgsz=self.imgsz, device=self.device)
            self.imgsz = self._onnx_backend.input_w
            logger.info(
                "Loaded lightweight ONNX detector model=%s device=%s imgsz=%d",
                self.model_path,
                self.device,
                self.imgsz,
            )
        else:
            from ultralytics import YOLO

            self._is_pt_model = suffix in {".pt", ""}
            self.model = YOLO(self.model_path, task="detect")
            if self._is_pt_model:
                try:
                    self.model.to(self.device)
                except Exception as exc:
                    logger.warning("Failed to move model to %s (%s); using CPU.", self.device, exc)
                    self.device = "cpu"
                    self.model.to("cpu")
            logger.info(
                "Loaded Ultralytics detector model=%s device=%s imgsz=%d",
                self.model_path,
                self.device,
                self.imgsz,
            )

    def detect_raw(self, frame: np.ndarray) -> List[Dict]:
        """Run raw model inference on a BGR frame without temporal filtering."""
        self.frame_count += 1
        if self.frame_skip > 1 and (self.frame_count % self.frame_skip != 0) and self.last_detections:
            return list(self.last_detections)

        if self._onnx_backend is not None:
            detections = self._onnx_backend.infer(frame, self.threshold_conf)
            self.last_detections = detections
            return detections

        predict_kwargs = {
            "imgsz": self.imgsz,
            "conf": self.threshold_conf,
            "verbose": False,
        }
        if self._is_pt_model:
            predict_kwargs["device"] = self.device

        results = self.model(frame, **predict_kwargs)
        detections = []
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

    def detect(self, frame: np.ndarray, apply_filter: bool = True) -> List[Dict]:
        """Run object detection and apply false-positive filtering if configured."""
        raw = self.detect_raw(frame)
        if apply_filter and self.detection_filter is not None:
            h, w = frame.shape[:2]
            return self.detection_filter.filter_frame(raw, frame_width=w, frame_height=h)
        return [det for det in raw if float(det.get("confidence", 0.0)) >= self.threshold_conf]
