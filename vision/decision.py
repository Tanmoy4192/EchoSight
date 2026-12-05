"""Scored priority engine with cooldowns and emergency interrupt rules."""

import time
from typing import Dict, List, Optional, Tuple


DEFAULT_HAZARD_WEIGHTS: Dict[str, float] = {
    "car": 4.0,
    "bus": 4.0,
    "truck": 4.0,
    "motorcycle": 3.5,
    "auto_rickshaw": 3.5,
    "bicycle": 3.0,
    "stairs": 3.8,
    "pothole": 3.6,
    "speed_breaker": 3.0,
    "open_drain": 3.8,
    "pole": 2.8,
    "cow": 3.0,
    "person": 2.5,
    "dog": 2.2,
    "chair": 2.0,
    "table": 2.0,
    "dining table": 2.0,
    "barricade": 3.2,
    "bottle": 0.8,
    "cup": 0.7,
    "book": 0.5,
}

DEFAULT_CLOSENESS_WEIGHTS: Dict[str, float] = {
    "very close": 3.0,
    "near": 1.5,
    "close": 1.5,
    "far": 0.4,
}

DEFAULT_POSITION_WEIGHTS: Dict[str, float] = {
    "ahead": 2.0,
    "left": 1.0,
    "right": 1.0,
}


class DecisionEngine:
    """Scores detections by hazard, closeness, approach, and path; gates speech with cooldowns."""

    def __init__(
        self,
        hazard_weights: Optional[Dict[str, float]] = None,
        closeness_weights: Optional[Dict[str, float]] = None,
        position_weights: Optional[Dict[str, float]] = None,
        default_hazard_weight: float = 1.5,
        approaching_multiplier: float = 1.5,
        global_cooldown_sec: float = 2.0,
        per_object_cooldown_sec: float = 8.0,
        emergency_cooldown_sec: float = 1.2,
    ) -> None:
        self.hazard_weights = dict(hazard_weights or DEFAULT_HAZARD_WEIGHTS)
        self.closeness_weights = dict(closeness_weights or DEFAULT_CLOSENESS_WEIGHTS)
        self.position_weights = dict(position_weights or DEFAULT_POSITION_WEIGHTS)
        self.default_hazard_weight = default_hazard_weight
        self.approaching_multiplier = approaching_multiplier

        self.global_cooldown_sec = global_cooldown_sec
        self.per_object_cooldown_sec = per_object_cooldown_sec
        self.emergency_cooldown_sec = emergency_cooldown_sec

        self._last_global_spoken_at: float = 0.0
        self._last_spoken_by_object: Dict[str, Tuple[float, str]] = {}
        self._last_state_signature: Optional[str] = None
        self.repeated_announcements: int = 0

    def reset(self) -> None:
        """Reset cooldown and speech state."""
        self._last_global_spoken_at = 0.0
        self._last_spoken_by_object.clear()
        self._last_state_signature = None
        self.repeated_announcements = 0

    def score_detection(self, detection: Dict) -> float:
        """Compute priority score = hazard * closeness * approaching * in_path."""
        label = str(detection.get("label", "")).lower()
        distance = str(detection.get("distance", "far")).lower()
        position = str(detection.get("position", "")).lower()
        approaching = bool(detection.get("approaching", False))

        hazard_w = self.hazard_weights.get(label, self.default_hazard_weight)
        close_w = self.closeness_weights.get(distance, 0.4)
        pos_w = self.position_weights.get(position, 0.5)
        approach_w = self.approaching_multiplier if approaching else 1.0

        return round(hazard_w * close_w * approach_w * pos_w, 3)

    def selection(self, detections: Optional[List[Dict]]) -> Optional[Dict]:
        """Return the single highest-priority detection (with 'score' attached) or None."""
        if not detections:
            return None

        best_det: Optional[Dict] = None
        best_score = -1.0

        for det in detections:
            # Skip far non-center objects that add clutter unless approaching
            dist = str(det.get("distance", "far")).lower()
            pos = str(det.get("position", "")).lower()
            if dist == "far" and pos != "ahead" and not det.get("approaching", False):
                continue

            score = self.score_detection(det)
            if score > best_score:
                best_score = score
                best_det = dict(det)
                best_det["score"] = score

        return best_det

    @staticmethod
    def _object_key(detection: Dict) -> str:
        track_id = detection.get("track_id")
        label = str(detection.get("label", "object")).lower()
        if track_id is not None:
            return f"id:{track_id}"
        return f"fallback:{label}:{detection.get('position', '')}"

    @staticmethod
    def _state_signature(detection: Dict) -> str:
        return (
            f"{str(detection.get('label', '')).lower()}:"
            f"{detection.get('position', '')}:"
            f"{detection.get('distance', '')}"
        )

    def is_emergency(self, detection: Dict) -> bool:
        """A very close hazard directly ahead interrupts normal cooldowns."""
        return (
            str(detection.get("distance", "")).lower() == "very close"
            and str(detection.get("position", "")).lower() == "ahead"
        )

    def select_for_speech(
        self,
        detections: Optional[List[Dict]],
        now: Optional[float] = None,
    ) -> Optional[Dict]:
        """Select top detection and apply change-based, global, and per-object cooldowns."""
        current_time = time.monotonic() if now is None else now
        top = self.selection(detections)
        if top is None:
            self._last_state_signature = None
            return None

        emergency = self.is_emergency(top)
        obj_key = self._object_key(top)
        sig = self._state_signature(top)

        if emergency:
            if (current_time - self._last_global_spoken_at) < self.emergency_cooldown_sec:
                return None
        else:
            if (current_time - self._last_global_spoken_at) < self.global_cooldown_sec:
                return None

            last_obj_info = self._last_spoken_by_object.get(obj_key)
            if last_obj_info is not None:
                last_obj_time, last_obj_sig = last_obj_info
                if (current_time - last_obj_time) < self.per_object_cooldown_sec:
                    # Allow early re-announce only if object moved closer to very close
                    if not (sig != last_obj_sig and top.get("distance") == "very close"):
                        return None

            if sig == self._last_state_signature:
                return None

        if sig == self._last_state_signature and not emergency:
            self.repeated_announcements += 1

        self._last_global_spoken_at = current_time
        self._last_spoken_by_object[obj_key] = (current_time, sig)
        self._last_state_signature = sig

        top["emergency"] = emergency
        return top


# Backward-compatible alias for existing imports
decisionEngine = DecisionEngine
