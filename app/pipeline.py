"""Shared EchoSight processing pipeline and rolling telemetry store."""

import time
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import EchoSightSettings, load_settings
from app.logging_config import get_logger
from audio.messages import (
    format_alert,
    format_camera_dark,
    format_find_object,
    format_navigation,
    format_no_obstacles,
    format_no_text,
    normalize_language,
)
from audio.sarvam_tts import SarvamTTSService
from ocr.ocr_reader import OCRReader
from vision.decision import DecisionEngine, normalize_walking_mode
from vision.depth import DepthEstimator
from vision.detector import ObjectDetector
from vision.filters import DetectionFilter
from vision.fusion import Fusion
from vision.navigation import NavigationEngine
from vision.scene import SceneDescriber
from vision.tracker import SimpleTracker

logger = get_logger("app.pipeline")


class MetricsStore:
    """Thread/async-friendly rolling metrics for FPS, per-stage latency, and class counts."""

    def __init__(self, window: int = 100) -> None:
        self.window = window
        self.stage_samples: Dict[str, Deque[float]] = {
            "decode_ms": deque(maxlen=window),
            "inference_ms": deque(maxlen=window),
            "tracking_ms": deque(maxlen=window),
            "logic_ms": deque(maxlen=window),
            "tts_ms": deque(maxlen=window),
            "total_ms": deque(maxlen=window),
        }
        self.frame_timestamps: Deque[float] = deque(maxlen=window)
        self.class_counts: Counter = Counter()
        self.frames_processed: int = 0
        self.frames_dropped: int = 0
        self.alerts_spoken: int = 0
        self.ocr_requests: int = 0
        self.recent_alerts: Deque[Dict[str, Any]] = deque(maxlen=15)

    def record_frame(
        self,
        timings: Dict[str, float],
        detections: List[Dict],
        alert_text: Optional[str] = None,
        tts_source: Optional[str] = None,
    ) -> None:
        self.frames_processed += 1
        self.frame_timestamps.append(time.monotonic())
        for k, dq in self.stage_samples.items():
            dq.append(float(timings.get(k, 0.0)))
        for det in detections:
            self.class_counts[str(det.get("label", "unknown"))] += 1
        if alert_text:
            self.alerts_spoken += 1
            self.recent_alerts.appendleft(
                {
                    "text": alert_text,
                    "tts_source": tts_source or "none",
                    "timestamp": round(time.time(), 2),
                }
            )

    def record_drop(self) -> None:
        self.frames_dropped += 1

    def snapshot(
        self,
        detector_info: Optional[Dict[str, Any]] = None,
        filter_rejected: Optional[Dict[str, int]] = None,
        tts_stats: Optional[Dict[str, Any]] = None,
        repeated_announcements: int = 0,
    ) -> Dict[str, Any]:
        fps = 0.0
        if len(self.frame_timestamps) >= 2:
            span = self.frame_timestamps[-1] - self.frame_timestamps[0]
            if span > 0:
                fps = round((len(self.frame_timestamps) - 1) / span, 2)

        avg_latencies = {
            k: round(sum(dq) / len(dq), 2) if dq else 0.0
            for k, dq in self.stage_samples.items()
        }

        return {
            "fps": fps,
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
            "alerts_spoken": self.alerts_spoken,
            "ocr_requests": self.ocr_requests,
            "repeated_announcements": repeated_announcements,
            "avg_latency_ms": avg_latencies,
            "detections_per_class": dict(self.class_counts),
            "filtered_rejections": filter_rejected or {},
            "recent_alerts": list(self.recent_alerts),
            "detector": detector_info or {},
            "tts": tts_stats or {},
        }


class EchoSightPipeline:
    """End-to-end frame processing pipeline shared across Web and Local modes."""

    def __init__(
        self,
        settings: Optional[EchoSightSettings] = None,
        detector: Optional[Any] = None,
        tts: Optional[SarvamTTSService] = None,
        ocr_reader: Optional[OCRReader] = None,
        metrics: Optional[MetricsStore] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.det_filter = DetectionFilter(
            default_confidence=self.settings.detector.default_confidence,
            class_confidence=self.settings.detector.class_confidence,
            min_box_area_ratio=self.settings.detector.min_box_area_ratio,
            min_box_width_px=self.settings.detector.min_box_width_px,
            min_box_height_px=self.settings.detector.min_box_height_px,
            aspect_ratio_limits=self.settings.detector.aspect_ratio_limits,
            confirmation_frames=self.settings.detector.confirmation_frames,
            confirmation_iou_threshold=self.settings.detector.confirmation_iou_threshold,
        )
        self.detector = detector or ObjectDetector(
            model_path=self.settings.detector.model_path,
            threshold_conf=self.settings.detector.default_confidence,
            device=self.settings.detector.device,
            imgsz=self.settings.detector.imgsz,
            frame_skip=self.settings.detector.frame_skip,
            detection_filter=self.det_filter,
        )
        self.tracker = SimpleTracker(
            iou_threshold=self.settings.tracker.iou_threshold,
            max_misses=self.settings.tracker.max_misses,
            history_length=self.settings.tracker.history_length,
            approaching_growth_threshold=self.settings.tracker.approaching_growth_threshold,
        )
        self.depth = DepthEstimator(
            frame_height=self.settings.camera.process_height,
            frame_width=self.settings.camera.process_width,
            window_size=self.settings.depth.smoothing_window,
            focal_length_px=self.settings.depth.focal_length_px,
            very_close_m=self.settings.depth.very_close_m,
            near_m=self.settings.depth.near_m,
            known_heights_m=self.settings.depth.known_heights_m,
            default_height_m=self.settings.depth.default_height_m,
            walking_speed_mps=self.settings.depth.walking_speed_mps,
            reaction_time_sec=self.settings.depth.reaction_time_sec,
            system_latency_sec=self.settings.depth.system_latency_sec,
            approaching_lead_m=self.settings.depth.approaching_lead_m,
            use_latency_aware_thresholds=self.settings.depth.use_latency_aware_thresholds,
        )
        self.fusion = Fusion(
            frame_width=self.settings.camera.process_width,
            left_boundary_ratio=self.settings.fusion.left_boundary_ratio,
            right_boundary_ratio=self.settings.fusion.right_boundary_ratio,
        )
        self.decision = DecisionEngine(
            hazard_weights=self.settings.decision.hazard_weights,
            closeness_weights=self.settings.decision.closeness_weights,
            position_weights=self.settings.decision.position_weights,
            default_hazard_weight=self.settings.decision.default_hazard_weight,
            approaching_multiplier=self.settings.decision.approaching_multiplier,
            global_cooldown_sec=self.settings.decision.global_cooldown_sec,
            per_object_cooldown_sec=self.settings.decision.per_object_cooldown_sec,
            emergency_cooldown_sec=self.settings.decision.emergency_cooldown_sec,
            emergency_repeat_sec=self.settings.decision.emergency_repeat_sec,
            emergency_max_m=self.settings.decision.emergency_max_m,
            same_state_repeat_sec=self.settings.decision.same_state_repeat_sec,
            signature_ttl_sec=self.settings.decision.signature_ttl_sec,
            walking_mode=self.settings.decision.walking_mode,
        )
        self.navigation = NavigationEngine(
            cooldown_sec=self.settings.decision.navigation_cooldown_sec,
        )
        self.scene = SceneDescriber()
        self.ocr_reader = ocr_reader or OCRReader(
            tesseract_cmd=self.settings.ocr.tesseract_cmd,
            oem=self.settings.ocr.oem,
            psm=self.settings.ocr.psm,
            upscale_min_width=self.settings.ocr.upscale_min_width,
        )
        self.tts = tts or SarvamTTSService(
            api_key=self.settings.sarvam_api_key,
            cache_dir=self.settings.audio.audio_cache_dir,
            model=self.settings.audio.sarvam_model,
            speaker=self.settings.audio.sarvam_speaker,
            output_codec=self.settings.audio.sarvam_output_codec,
            pace=self.settings.audio.sarvam_pace,
            daily_api_cap=self.settings.audio.daily_sarvam_tts_cap,
            cache_only=self.settings.server.public_demo_cache_only,
            enable_pyttsx3_fallback=self.settings.audio.enable_pyttsx3_fallback,
            pyttsx3_rate=self.settings.audio.pyttsx3_rate,
        )
        self.metrics = metrics or MetricsStore()
        self._last_nav_action: Optional[str] = None
        self._nav_pause_until: float = 0.0
        self._last_speech_at: float = 0.0
        self._last_find_target: Optional[str] = None
        self._last_find_key: Optional[str] = None
        self._last_find_at: float = 0.0
        self._last_dark_alert_at: float = 0.0

    def clone_for_session(self) -> "EchoSightPipeline":
        """Create a lightweight per-client pipeline sharing heavy detector/OCR/TTS/metrics."""
        return EchoSightPipeline(
            settings=self.settings,
            detector=self.detector,
            tts=self.tts,
            ocr_reader=self.ocr_reader,
            metrics=self.metrics,
        )

    def _ensure_geometry(self, width: int, height: int) -> None:
        if self.fusion.frame_width != width:
            self.fusion = Fusion(
                frame_width=width,
                left_boundary_ratio=self.settings.fusion.left_boundary_ratio,
                right_boundary_ratio=self.settings.fusion.right_boundary_ratio,
            )
        if self.depth.frame_height != height or self.depth.frame_width != width:
            self.depth = DepthEstimator(
                frame_height=height,
                frame_width=width,
                window_size=self.settings.depth.smoothing_window,
                focal_length_px=self.settings.depth.focal_length_px,
                very_close_m=self.settings.depth.very_close_m,
                near_m=self.settings.depth.near_m,
                known_heights_m=self.settings.depth.known_heights_m,
                default_height_m=self.settings.depth.default_height_m,
                walking_speed_mps=self.settings.depth.walking_speed_mps,
                reaction_time_sec=self.settings.depth.reaction_time_sec,
                system_latency_sec=self.settings.depth.system_latency_sec,
                approaching_lead_m=self.settings.depth.approaching_lead_m,
                use_latency_aware_thresholds=self.settings.depth.use_latency_aware_thresholds,
            )

    @staticmethod
    def decode_jpeg(image_bytes: bytes) -> Optional[np.ndarray]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        language: str = "en-IN",
        find_target: Optional[str] = None,
        decode_ms: float = 0.0,
        now: Optional[float] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run detection, tracking, depth/fusion, priority decision, and TTS on one frame."""
        t_start = time.perf_counter()
        lang = normalize_language(language)
        active_mode = normalize_walking_mode(mode or self.settings.decision.walking_mode)
        current_time = time.monotonic() if now is None else now

        proc_w = self.settings.camera.process_width
        proc_h = self.settings.camera.process_height
        resized = cv2.resize(frame_bgr, (proc_w, proc_h))
        self._ensure_geometry(proc_w, proc_h)

        # 1. Inference (+ filtering inside detector)
        t_inf0 = time.perf_counter()
        detections = self.detector.detect(resized, apply_filter=True)
        inference_ms = (time.perf_counter() - t_inf0) * 1000.0

        # 2. Tracking
        t_trk0 = time.perf_counter()
        tracked = self.tracker.update(detections)
        tracking_ms = (time.perf_counter() - t_trk0) * 1000.0

        # 3. Fusion + calibrated depth + priority engine
        t_log0 = time.perf_counter()
        avg_total_ms = (
            sum(self.metrics.stage_samples["total_ms"]) / len(self.metrics.stage_samples["total_ms"])
            if self.metrics.stage_samples["total_ms"]
            else self.settings.depth.system_latency_sec * 1000.0
        )
        measured_latency_sec = max(self.settings.depth.system_latency_sec, avg_total_ms / 1000.0)

        enriched: List[Dict[str, Any]] = []
        for det in tracked:
            bbox = det["bbox"]
            tid = det.get("track_id")
            item = dict(det)
            item["position"] = self.fusion.get_position(bbox, track_id=tid)
            item["distance_m"] = self.depth.estimate_meters(bbox, item["label"], track_id=tid)
            item["distance"] = self.depth.bucket_from_meters(
                item["distance_m"],
                approaching=bool(item.get("approaching", False)),
                measured_latency_sec=measured_latency_sec,
                track_id=tid,
            )
            item["score"] = self.decision.score_detection(item)
            enriched.append(item)

        alert_text: Optional[str] = None
        emergency = False
        alert_type = "none"

        if current_time >= self._nav_pause_until:
            if find_target:
                target_norm = find_target.strip().lower()
                matches = [d for d in enriched if target_norm in str(d["label"]).lower()]
                if matches:
                    top_match = max(matches, key=lambda d: d["score"])
                    find_key = (
                        f"{target_norm}:{top_match['label']}:"
                        f"{top_match['position']}:{top_match['distance']}"
                    )
                    is_new_target = target_norm != self._last_find_target
                    is_changed_state = find_key != self._last_find_key
                    since_find = current_time - self._last_find_at
                    since_speech = current_time - self._last_speech_at
                    allow_find = (
                        (is_new_target and since_find >= 1.5)
                        or (is_changed_state and since_speech >= 2.0)
                        or (
                            since_find >= self.settings.decision.find_cooldown_sec
                            and since_speech >= self.settings.decision.global_cooldown_sec
                        )
                    )
                    if allow_find:
                        alert_text = format_find_object(
                            top_match["label"],
                            top_match["position"],
                            top_match["distance"],
                            found=True,
                            language=lang,
                        )
                        alert_type = "find"
                        self._last_find_target = target_norm
                        self._last_find_key = find_key
                        self._last_find_at = current_time
                        self._last_speech_at = current_time
                        self.decision._last_global_spoken_at = current_time
            else:
                self._last_find_target = None
                self._last_find_key = None

            if alert_text is None and active_mode != "quiet":
                selected = self.decision.select_for_speech(
                    enriched,
                    now=current_time,
                    mode=active_mode,
                )
                if selected is not None:
                    emergency = bool(selected.get("emergency", False))
                    alert_text = format_alert(
                        selected["label"],
                        selected["position"],
                        selected["distance"],
                        language=lang,
                        emergency=emergency,
                    )
                    alert_type = "emergency" if emergency else "hazard"
                    self._last_speech_at = current_time
                elif (current_time - self._last_speech_at) >= self.settings.decision.global_cooldown_sec:
                    nav_action = self.navigation.decide_for_speech(
                        enriched,
                        now=current_time,
                        mode=active_mode,
                    )
                    if nav_action:
                        alert_text = format_navigation(nav_action, language=lang)
                        self._last_nav_action = nav_action
                        alert_type = "navigation"
                        self._last_speech_at = current_time
                        self.decision._last_global_spoken_at = current_time
                    elif not enriched and float(resized.mean()) < 10.0:
                        if (current_time - self._last_dark_alert_at) >= 15.0 and (
                            current_time - self._last_speech_at
                        ) >= self.settings.decision.global_cooldown_sec:
                            alert_text = format_camera_dark(lang)
                            alert_type = "system"
                            self._last_dark_alert_at = current_time
                            self._last_speech_at = current_time

        logic_ms = (time.perf_counter() - t_log0) * 1000.0

        # 4. TTS synthesis (cache / Sarvam / client fallback)
        t_tts0 = time.perf_counter()
        audio_b64: Optional[str] = None
        tts_source = "none"
        if alert_text:
            audio_b64, tts_source = self.tts.synthesize_base64(alert_text, language=lang)
        tts_ms = (time.perf_counter() - t_tts0) * 1000.0

        total_ms = decode_ms + (time.perf_counter() - t_start) * 1000.0
        timings = {
            "decode_ms": round(decode_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "tracking_ms": round(tracking_ms, 2),
            "logic_ms": round(logic_ms, 2),
            "tts_ms": round(tts_ms, 2),
            "total_ms": round(total_ms, 2),
        }

        self.metrics.record_frame(timings, enriched, alert_text=alert_text, tts_source=tts_source)

        return {
            "type": "frame_result",
            "frame_size": {"width": proc_w, "height": proc_h},
            "detections": enriched,
            "alert": {
                "type": alert_type,
                "text": alert_text,
                "language": lang,
                "emergency": emergency,
                "audio_base64": audio_b64,
                "audio_mime": self.tts.mime_type if audio_b64 else None,
                "tts_source": tts_source,
            }
            if alert_text
            else None,
            "timings": timings,
            "fps": self.metrics.snapshot().get("fps", 0.0),
        }

    def run_ocr(self, frame_bgr: np.ndarray, language: str = "en-IN") -> Dict[str, Any]:
        """Run on-demand OCR and pause navigation speech briefly."""
        lang = normalize_language(language)
        self.metrics.ocr_requests += 1
        lines = self.ocr_reader.read(frame_bgr)
        text = " ".join(lines) if lines else format_no_text(lang)
        audio_b64, tts_source = self.tts.synthesize_base64(text, language=lang)
        self._nav_pause_until = time.monotonic() + self.settings.ocr.pause_seconds

        return {
            "type": "ocr_result",
            "lines": lines,
            "text": text,
            "language": lang,
            "audio_base64": audio_b64,
            "audio_mime": self.tts.mime_type if audio_b64 else None,
            "tts_source": tts_source,
        }

    def describe_scene(self, frame_bgr: np.ndarray, language: str = "en-IN") -> Dict[str, Any]:
        """Run on-demand scene description across all visible objects."""
        lang = normalize_language(language)
        proc_w = self.settings.camera.process_width
        proc_h = self.settings.camera.process_height
        resized = cv2.resize(frame_bgr, (proc_w, proc_h))
        self._ensure_geometry(proc_w, proc_h)

        detections = self.detector.detect(resized, apply_filter=False)
        enriched = []
        for det in detections:
            bbox = det["bbox"]
            item = dict(det)
            item["position"] = self.fusion.get_position(bbox)
            item["distance_m"] = self.depth.estimate_meters(bbox, item["label"])
            item["distance"] = self.depth.bucket_from_meters(item["distance_m"])
            enriched.append(item)

        if not enriched:
            text = format_no_obstacles(lang)
        elif lang == "en-IN":
            text = self.scene.describe_full_scene(enriched)
        else:
            parts = [
                format_alert(d["label"], d["position"], d["distance"], language=lang)
                for d in enriched[:3]
            ]
            text = ". ".join(parts)

        audio_b64, tts_source = self.tts.synthesize_base64(text, language=lang)
        self._nav_pause_until = time.monotonic() + self.settings.ocr.pause_seconds
        return {
            "type": "scene_result",
            "text": text,
            "language": lang,
            "detections": enriched,
            "audio_base64": audio_b64,
            "audio_mime": self.tts.mime_type if audio_b64 else None,
            "tts_source": tts_source,
        }

    def metrics_snapshot(self) -> Dict[str, Any]:
        detector_info = {
            "model_path": getattr(self.detector, "model_path", "unknown"),
            "device": getattr(self.detector, "device", "unknown"),
            "imgsz": getattr(self.detector, "imgsz", 0),
        }
        tts_stats = {
            "has_sarvam_api": self.tts.has_remote_tts,
            "cache_only": self.tts.cache_only,
            "model": self.tts.model,
            "cached_phrases": self.tts.count_cached_phrases(),
            "cached_phrases_at_startup": self.tts.cached_phrases_at_startup,
            "cache_hits": self.tts.cache_hits,
            "cache_misses": self.tts.cache_misses,
            "api_calls": self.tts.api_calls,
            "daily_calls_used": self.tts.daily_calls_used,
            "daily_api_cap": self.tts.daily_api_cap,
        }
        return self.metrics.snapshot(
            detector_info=detector_info,
            filter_rejected=dict(self.det_filter.rejected_counts),
            tts_stats=tts_stats,
            repeated_announcements=self.decision.repeated_announcements,
        )
