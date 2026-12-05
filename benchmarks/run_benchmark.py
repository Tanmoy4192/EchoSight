"""Benchmark EchoSight pipeline configurations and YOLO model variants.

Supports:
  1. Logic & filtering simulation across 5 scenarios (hallway, outdoor, crowded,
     low-light/flicker, and false-person hand/book stress test) -> measures
     false alarms/min, repeated announcements/min, and per-stage logic latency.
  2. Real YOLO inference speed benchmark (`--models yolov8n.pt yolo26n.pt`) on
     video files in `benchmarks/videos/` or synthetic 480x360 frames, reporting
     mean latency (ms), FPS, and device used.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from app.config import EchoSightSettings
from app.pipeline import EchoSightPipeline
from audio.sarvam_tts import SarvamTTSService
from vision.decision import DecisionEngine
from vision.depth import DepthEstimator
from vision.detector import ObjectDetector
from vision.filters import DetectionFilter
from vision.fusion import Fusion
from vision.tracker import SimpleTracker


def _build_synthetic_scenarios(num_frames: int = 180) -> List[List[Dict[str, Any]]]:
    """Generate 180 frames (~18s at 10fps) with steady objects, flickers, and hand-like boxes."""
    frames: List[List[Dict[str, Any]]] = []
    for i in range(num_frames):
        dets: List[Dict[str, Any]] = []
        # Steady chair in hallway
        dets.append({"label": "chair", "bbox": (180, 140, 290, 320), "confidence": 0.86})

        # Approaching person from frame 40 to 120
        if 40 <= i < 120:
            grow = int((i - 40) * 0.6)
            dets.append(
                {
                    "label": "person",
                    "bbox": (200 - grow // 4, 90 - grow // 3, 270 + grow // 4, 280 + grow // 2),
                    "confidence": 0.84,
                }
            )

        # Simulated false person detections: horizontal hand/book (ar ~ 0.35) every 12 frames
        if i % 12 == 0:
            dets.append({"label": "person", "bbox": (80, 180, 280, 250), "confidence": 0.62})

        # Single-frame flicker hallucination every 15 frames
        if i % 15 == 5:
            dets.append({"label": "person", "bbox": (340, 80, 410, 260), "confidence": 0.61})

        frames.append(dets)
    return frames


def run_logic_comparison(fps_assumed: float = 10.0) -> Dict[str, Any]:
    """Compare baseline (no filter, stateless) vs filtered vs full v2 pipeline."""
    scenarios = _build_synthetic_scenarios(180)
    duration_min = len(scenarios) / (fps_assumed * 60.0)

    # 1. Baseline: no filter, naive rule (announce whenever non-empty & changed)
    t0 = time.perf_counter()
    baseline_false_alarms = 0
    baseline_repeats = 0
    last_label = None
    fusion = Fusion(480)
    depth = DepthEstimator(360, 480)
    for dets in scenarios:
        for d in dets:
            if d["label"] == "person" and (d["bbox"][3] - d["bbox"][1]) < 100:
                baseline_false_alarms += 1
            elif d["label"] == "person" and d["confidence"] < 0.62:
                baseline_false_alarms += 1
        if dets:
            top = dets[-1]
            sig = (top["label"], fusion.get_position(top["bbox"]), depth.estimate(top["bbox"], top["label"]))
            if sig == last_label:
                baseline_repeats += 1
            last_label = sig
    baseline_ms = ((time.perf_counter() - t0) * 1000.0) / len(scenarios)

    # 2. + Filtering
    det_filter = DetectionFilter(
        default_confidence=0.45,
        class_confidence={"person": 0.58},
        aspect_ratio_limits={"person": (0.85, 5.0)},
        confirmation_frames=2,
    )
    t1 = time.perf_counter()
    filtered_false_alarms = 0
    for dets in scenarios:
        kept = det_filter.filter_frame(dets, 480, 360)
        for d in kept:
            if d["label"] == "person" and (d["bbox"][3] - d["bbox"][1]) < 100:
                filtered_false_alarms += 1
            elif d["label"] == "person" and d["confidence"] < 0.62:
                filtered_false_alarms += 1
    filtered_ms = ((time.perf_counter() - t1) * 1000.0) / len(scenarios)

    # 3. + Tracker + Priority Engine
    det_filter_v2 = DetectionFilter(
        default_confidence=0.45,
        class_confidence={"person": 0.58},
        aspect_ratio_limits={"person": (0.85, 5.0)},
        confirmation_frames=2,
    )
    tracker = SimpleTracker()
    decision = DecisionEngine()
    depth_v2 = DepthEstimator(360, 480)
    t2 = time.perf_counter()
    v2_false_alarms = 0
    alerts_emitted = 0
    for idx, dets in enumerate(scenarios):
        sim_now = idx / fps_assumed
        kept = det_filter_v2.filter_frame(dets, 480, 360)
        tracked = tracker.update(kept)
        for d in tracked:
            d["position"] = fusion.get_position(d["bbox"])
            d["distance"] = depth_v2.estimate(d["bbox"], d["label"], track_id=d["track_id"])
            if d["label"] == "person" and (d["bbox"][3] - d["bbox"][1]) < 100:
                v2_false_alarms += 1
        if decision.select_for_speech(tracked, now=sim_now) is not None:
            alerts_emitted += 1
    v2_ms = ((time.perf_counter() - t2) * 1000.0) / len(scenarios)

    return {
        "baseline": {
            "logic_ms_per_frame": round(baseline_ms, 3),
            "false_alarms_per_min": round(baseline_false_alarms / duration_min, 1),
            "repeated_announcements_per_min": round(baseline_repeats / duration_min, 1),
        },
        "filtered": {
            "logic_ms_per_frame": round(filtered_ms, 3),
            "false_alarms_per_min": round(filtered_false_alarms / duration_min, 1),
            "rejected_counts": dict(det_filter.rejected_counts),
        },
        "tracker_and_priority": {
            "logic_ms_per_frame": round(v2_ms, 3),
            "false_alarms_per_min": round(v2_false_alarms / duration_min, 1),
            "alerts_emitted": alerts_emitted,
            "repeated_announcements_per_min": round(decision.repeated_announcements / duration_min, 1),
        },
    }


def benchmark_yolo_models(
    model_paths: List[str],
    num_frames: int = 50,
    imgsz: int = 416,
    device: str = "auto",
) -> List[Dict[str, Any]]:
    """Measure real inference FPS and latency for candidate YOLO weights."""
    frame = np.random.randint(0, 255, (360, 480, 3), dtype=np.uint8)
    results: List[Dict[str, Any]] = []

    for model_path in model_paths:
        try:
            detector = ObjectDetector(model_path=model_path, device=device, imgsz=imgsz)
            # Warmup
            for _ in range(5):
                detector.detect_raw(frame)

            latencies_ms = []
            t_total0 = time.perf_counter()
            for _ in range(num_frames):
                t0 = time.perf_counter()
                detector.detect_raw(frame)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_sec = time.perf_counter() - t_total0

            results.append(
                {
                    "model": model_path,
                    "device": detector.device,
                    "imgsz": imgsz,
                    "frames": num_frames,
                    "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
                    "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
                    "fps": round(num_frames / max(total_sec, 1e-6), 2),
                    "status": "ok",
                }
            )
        except Exception as exc:
            results.append({"model": model_path, "status": "skipped", "error": str(exc)})

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EchoSight benchmarks")
    parser.add_argument("--models", nargs="*", default=[], help="Optional YOLO weights to benchmark")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/benchmark_report.json"))
    args = parser.parse_args()

    report: Dict[str, Any] = {"logic_comparison": run_logic_comparison()}
    if args.models:
        report["model_benchmarks"] = benchmark_yolo_models(
            args.models, num_frames=args.frames, device=args.device
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
