"""Calibrated pinhole distance estimation with per-track smoothing and latency-aware thresholds."""

from collections import deque
from typing import Deque, Dict, Optional, Sequence


DEFAULT_KNOWN_HEIGHTS_M: Dict[str, float] = {
    "person": 1.65,
    "car": 1.50,
    "bus": 3.00,
    "truck": 2.80,
    "motorcycle": 1.15,
    "bicycle": 1.05,
    "auto_rickshaw": 1.75,
    "chair": 0.85,
    "dining table": 0.75,
    "table": 0.75,
    "bottle": 0.25,
    "dog": 0.55,
    "cow": 1.35,
    "pole": 2.50,
    "stairs": 1.20,
    "pothole": 0.30,
    "speed_breaker": 0.20,
    "door": 2.00,
    "bag": 0.45,
    "backpack": 0.45,
}


def calibrate_focal_length(
    measured_distance_m: float,
    known_height_m: float,
    box_height_px: float,
) -> float:
    """Compute effective focal length in pixels from a tape-measure calibration sample."""
    if measured_distance_m <= 0 or known_height_m <= 0 or box_height_px <= 0:
        raise ValueError("Calibration inputs must all be positive.")
    return (box_height_px * measured_distance_m) / known_height_m


def compute_latency_aware_threshold_m(
    base_very_close_m: float,
    walking_speed_mps: float = 1.3,
    system_latency_sec: float = 0.8,
    reaction_time_sec: float = 1.2,
    approaching: bool = False,
    approaching_lead_m: float = 0.7,
) -> float:
    """Compute minimum safe warning distance: walking_speed * (latency + reaction_time)."""
    stopping_dist = walking_speed_mps * (max(0.0, system_latency_sec) + max(0.0, reaction_time_sec))
    threshold = max(base_very_close_m, stopping_dist)
    if approaching:
        threshold += max(0.0, approaching_lead_m)
    return round(threshold, 2)


class DepthEstimator:
    """Estimates distance in metres and coarse buckets using class-specific heights.

    Maintains separate smoothing buffers per track_id (or per label when untracked)
    so multiple objects in the same frame do not contaminate each other's estimates.
    """

    def __init__(
        self,
        frame_height: int,
        frame_width: int,
        window_size: int = 5,
        focal_length_px: float = 360.0,
        very_close_m: float = 1.5,
        near_m: float = 3.5,
        known_heights_m: Optional[Dict[str, float]] = None,
        default_height_m: float = 1.0,
        walking_speed_mps: float = 1.3,
        reaction_time_sec: float = 1.2,
        system_latency_sec: float = 0.8,
        approaching_lead_m: float = 0.7,
        use_latency_aware_thresholds: bool = False,
    ) -> None:
        if frame_height <= 0 or frame_width <= 0:
            raise ValueError("frame_height and frame_width must be positive.")

        self.frame_height = frame_height
        self.frame_width = frame_width
        self.window_size = max(1, window_size)
        # Scale focal length proportionally if caller uses a different processing height than 360p
        self.focal_length_px = focal_length_px * (frame_height / 360.0)
        self.very_close_m = very_close_m
        self.near_m = near_m
        self.known_heights_m = dict(known_heights_m or DEFAULT_KNOWN_HEIGHTS_M)
        self.default_height_m = default_height_m

        self.walking_speed_mps = walking_speed_mps
        self.reaction_time_sec = reaction_time_sec
        self.system_latency_sec = system_latency_sec
        self.approaching_lead_m = approaching_lead_m
        self.use_latency_aware_thresholds = use_latency_aware_thresholds

        self._history_by_key: Dict[str, Deque[float]] = {}
        self._last_bucket_by_track: Dict[int, str] = {}

    def _get_history(self, key: str) -> Deque[float]:
        if key not in self._history_by_key:
            self._history_by_key[key] = deque(maxlen=self.window_size)
        return self._history_by_key[key]

    def reset(self) -> None:
        """Clear all smoothing histories."""
        self._history_by_key.clear()
        self._last_bucket_by_track.clear()

    def estimate_meters(
        self,
        bbox: Sequence[float],
        label: str,
        track_id: Optional[int] = None,
    ) -> float:
        """Estimate smoothed distance in metres using the pinhole camera model."""
        if bbox is None or len(bbox) != 4:
            return float("inf")

        _, y1, _, y2 = bbox
        box_h = max(1.0, float(y2 - y1))
        real_h = self.known_heights_m.get(str(label).lower(), self.default_height_m)
        raw_distance_m = (real_h * self.focal_length_px) / box_h

        key = f"track:{track_id}" if track_id is not None else f"label:{str(label).lower()}"
        history = self._get_history(key)
        history.append(raw_distance_m)
        return round(sum(history) / len(history), 2)

    def effective_thresholds(
        self,
        approaching: bool = False,
        measured_latency_sec: Optional[float] = None,
    ) -> tuple[float, float]:
        """Return (very_close_m, near_m), optionally adjusted for walking pace and latency."""
        if not self.use_latency_aware_thresholds:
            vc = self.very_close_m + (self.approaching_lead_m if approaching else 0.0)
            return vc, max(self.near_m, vc + 1.0)

        lat = self.system_latency_sec if measured_latency_sec is None else measured_latency_sec
        vc = compute_latency_aware_threshold_m(
            base_very_close_m=self.very_close_m,
            walking_speed_mps=self.walking_speed_mps,
            system_latency_sec=lat,
            reaction_time_sec=self.reaction_time_sec,
            approaching=approaching,
            approaching_lead_m=self.approaching_lead_m,
        )
        near = max(self.near_m, round(vc + 1.2, 2))
        return vc, near

    def bucket_from_meters(
        self,
        distance_m: float,
        approaching: bool = False,
        measured_latency_sec: Optional[float] = None,
        track_id: Optional[int] = None,
        hysteresis_m: float = 0.25,
    ) -> str:
        """Map continuous distance in metres to coarse safety bucket with optional track hysteresis."""
        vc, near = self.effective_thresholds(
            approaching=approaching,
            measured_latency_sec=measured_latency_sec,
        )
        prev = self._last_bucket_by_track.get(track_id) if track_id is not None else None
        h = max(0.0, hysteresis_m) if prev is not None else 0.0

        if prev == "very close":
            if distance_m <= vc + h:
                bucket = "very close"
            elif distance_m <= near:
                bucket = "near"
            else:
                bucket = "far"
        elif prev == "near":
            if distance_m <= max(0.2, vc - h):
                bucket = "very close"
            elif distance_m <= near + h:
                bucket = "near"
            else:
                bucket = "far"
        elif prev == "far":
            if distance_m <= vc:
                bucket = "very close"
            elif distance_m <= max(vc + 0.1, near - h):
                bucket = "near"
            else:
                bucket = "far"
        else:
            if distance_m <= vc:
                bucket = "very close"
            elif distance_m <= near:
                bucket = "near"
            else:
                bucket = "far"

        if track_id is not None:
            if len(self._last_bucket_by_track) > 128:
                self._last_bucket_by_track.clear()
            self._last_bucket_by_track[track_id] = bucket
        return bucket

    def estimate(
        self,
        bbox: Sequence[float],
        label: str,
        track_id: Optional[int] = None,
        approaching: bool = False,
    ) -> str:
        """Return coarse distance bucket ('very close', 'near', or 'far')."""
        distance_m = self.estimate_meters(bbox, label, track_id=track_id)
        return self.bucket_from_meters(distance_m, approaching=approaching)
