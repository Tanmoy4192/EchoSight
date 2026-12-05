"""Local desktop mode entrypoint for EchoSight."""

import argparse
import time

import cv2

from app.config import load_settings
from app.logging_config import get_logger, setup_logging
from audio.speaker import Speaker
from ocr.ocr_reader import OCRReader
from vision.camera import Camera
from vision.decision import DecisionEngine
from vision.depth import DepthEstimator
from vision.detector import ObjectDetector
from vision.filters import DetectionFilter
from vision.fusion import Fusion
from vision.navigation import NavigationEngine
from vision.scene import SceneDescriber
from vision.tracker import SimpleTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EchoSight local desktop assistive mode")
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (e.g. 0) or path to a video file",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to YOLO model weights (.pt, .onnx, or OpenVINO dir)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without OpenCV GUI window (useful for headless testing)",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Disable false-detection filtering (baseline mode)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()
    setup_logging(settings.log_level)
    logger = get_logger("main")

    source = args.source if args.source is not None else (
        settings.camera.video_source or settings.camera.index
    )
    model_path = args.model or settings.detector.model_path

    det_filter = None
    if not args.no_filter:
        det_filter = DetectionFilter(
            default_confidence=settings.detector.default_confidence,
            class_confidence=settings.detector.class_confidence,
            min_box_area_ratio=settings.detector.min_box_area_ratio,
            min_box_width_px=settings.detector.min_box_width_px,
            min_box_height_px=settings.detector.min_box_height_px,
            aspect_ratio_limits=settings.detector.aspect_ratio_limits,
            confirmation_frames=settings.detector.confirmation_frames,
            confirmation_iou_threshold=settings.detector.confirmation_iou_threshold,
        )

    camera = Camera(
        index=source,
        width=settings.camera.capture_width,
        height=settings.camera.capture_height,
    )
    detector = ObjectDetector(
        model_path=model_path,
        threshold_conf=settings.detector.default_confidence,
        device=settings.detector.device,
        imgsz=settings.detector.imgsz,
        frame_skip=settings.detector.frame_skip,
        detection_filter=det_filter,
    )
    tracker = SimpleTracker(
        iou_threshold=settings.tracker.iou_threshold,
        max_misses=settings.tracker.max_misses,
        history_length=settings.tracker.history_length,
        approaching_growth_threshold=settings.tracker.approaching_growth_threshold,
    )
    depth = DepthEstimator(
        frame_height=settings.camera.process_height,
        frame_width=settings.camera.process_width,
        window_size=settings.depth.smoothing_window,
        focal_length_px=settings.depth.focal_length_px,
        very_close_m=settings.depth.very_close_m,
        near_m=settings.depth.near_m,
        known_heights_m=settings.depth.known_heights_m,
        default_height_m=settings.depth.default_height_m,
    )
    fusion = Fusion(
        frame_width=settings.camera.process_width,
        left_boundary_ratio=settings.fusion.left_boundary_ratio,
        right_boundary_ratio=settings.fusion.right_boundary_ratio,
    )
    decision = DecisionEngine(
        hazard_weights=settings.decision.hazard_weights,
        closeness_weights=settings.decision.closeness_weights,
        position_weights=settings.decision.position_weights,
        default_hazard_weight=settings.decision.default_hazard_weight,
        approaching_multiplier=settings.decision.approaching_multiplier,
        global_cooldown_sec=settings.decision.global_cooldown_sec,
        per_object_cooldown_sec=settings.decision.per_object_cooldown_sec,
        emergency_cooldown_sec=settings.decision.emergency_cooldown_sec,
    )
    navigation = NavigationEngine()
    scene = SceneDescriber()
    speaker = Speaker(rate=settings.audio.pyttsx3_rate)
    ocr_reader = OCRReader(
        tesseract_cmd=settings.ocr.tesseract_cmd,
        oem=settings.ocr.oem,
        psm=settings.ocr.psm,
        upscale_min_width=settings.ocr.upscale_min_width,
    )

    last_nav_action = None
    nav_pause_until = 0.0
    prev_time = time.monotonic()

    logger.info("EchoSight local mode started. Press SPACE for OCR, D to describe scene, Q to quit.")

    try:
        while True:
            raw_frame = camera.get_frame()
            if raw_frame is None:
                break

            frame = cv2.resize(
                raw_frame,
                (settings.camera.process_width, settings.camera.process_height),
            )

            detections = detector.detect(frame, apply_filter=not args.no_filter)
            tracked = tracker.update(detections)

            detections_with_meta = []
            for det in tracked:
                bbox = det["bbox"]
                track_id = det.get("track_id")
                det["position"] = fusion.get_position(bbox)
                det["distance_m"] = depth.estimate_meters(bbox, det["label"], track_id=track_id)
                det["distance"] = depth.bucket_from_meters(det["distance_m"])
                detections_with_meta.append(det)

                if not args.no_display:
                    x1, y1, x2, y2 = bbox
                    color = (0, 0, 255) if det["distance"] == "very close" else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    tag = f"#{track_id} {det['label']} {det['distance_m']:.1f}m"
                    cv2.putText(
                        frame,
                        tag,
                        (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )

            now = time.monotonic()
            selected = decision.select_for_speech(detections_with_meta, now=now)
            nav_action = navigation.decide(detections_with_meta)

            key = -1
            if not args.no_display:
                current_time = time.monotonic()
                dt = max(current_time - prev_time, 1e-6)
                fps = 1.0 / dt
                prev_time = current_time
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("EchoSight - Local Mode", frame)
                key = cv2.waitKey(1) & 0xFF

            if key == 32:  # SPACE -> On-demand OCR
                ocr_results = ocr_reader.read(raw_frame.copy())
                sentence = " ".join(ocr_results) if ocr_results else "No text detected"
                logger.info("OCR: %s", sentence)
                speaker.say(sentence)
                nav_pause_until = time.monotonic() + settings.ocr.pause_seconds
                continue
            if key == ord("d"):  # D -> Describe scene
                summary = scene.describe_full_scene(detections_with_meta)
                logger.info("Scene: %s", summary)
                speaker.say(summary)
                nav_pause_until = time.monotonic() + settings.ocr.pause_seconds
                continue
            if key == ord("q"):
                break

            sentence = None
            if selected:
                sentence = scene.describe_object(selected)
            elif nav_action and nav_action != last_nav_action:
                sentence = scene.describe_navigation(nav_action)
                last_nav_action = nav_action

            if sentence and time.monotonic() > nav_pause_until:
                logger.info("Alert: %s", sentence)
                speaker.say(sentence)

    finally:
        camera.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
