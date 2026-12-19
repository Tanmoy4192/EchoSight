"""Scored priority engine with clutter filtering, hysteresis cooldowns, and emergency backoff."""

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
    "couch": 2.0,
    "bed": 2.0,
    "bench": 2.2,
    "door": 2.2,
    "barricade": 3.2,
    "fire hydrant": 2.8,
    "stop sign": 2.5,
    "traffic light": 2.0,
    "suitcase": 2.0,
    "backpack": 1.8,
    "bag": 1.8,
    "refrigerator": 2.0,
    "potted plant": 1.8,
    "bottle": 0.4,
    "cup": 0.4,
    "book": 0.3,
    "cell phone": 0.3,
    "laptop": 0.4,
    "tv": 0.4,
    "keyboard": 0.3,
    "mouse": 0.3,
    "remote": 0.3,
}

# Small tabletop / personal items that cause noisy false alarms while walking.
# They remain visible in detections for Find mode, Describe Scene, and Ask Echo.
CLUTTER_CLASSES = frozenset(
    {
        "bottle",
        "cup",
        "wine glass",
        "book",
        "cell phone",
        "remote",
        "keyboard",
        "mouse",
        "laptop",
        "tv",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
        "clock",
        "vase",
        "scissors",
        "teddy bear",
        "hair drier",
        "toothbrush",
        "tie",
    }
)

INDOOR_ONLY_OBSTACLES = frozenset(
    {
        "chair",
        "table",
        "dining table",
        "couch",
        "bed",
        "refrigerator",
        "sink",
        "toilet",
        "oven",
        "microwave",
        "toaster",
    }
)

VALID_WALKING_MODES = ("indoor", "outdoor", "quiet")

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


def normalize_walking_mode(mode: Optional[str]) -> str:
    clean = (mode or "indoor").strip().lower()
    if clean in VALID_WALKING_MODES:
        return clean
    return "indoor"


def is_walking_hazard(label: str, mode: str = "indoor") -> bool:
    """Return True if label should trigger automatic walking hazard alerts in mode."""
    active_mode = normalize_walking_mode(mode)
    if active_mode == "quiet":
        return False
    clean = str(label).strip().lower()
    if clean in CLUTTER_CLASSES:
        return False
    if active_mode == "outdoor" and clean in INDOOR_ONLY_OBSTACLES:
        return False
    return True


class DecisionEngine:
    """Scores detections by hazard, closeness, approach, and path; gates speech with cooldowns."""

    def __init__(
        self,
        hazard_weights: Optional[Dict[str, float]] = None,
        closeness_weights: Optional[Dict[str, float]] = None,
        position_weights: Optional[Dict[str, float]] = None,
        default_hazard_weight: float = 0.8,
        approaching_multiplier: float = 1.5,
        global_cooldown_sec: float = 3.0,
        per_object_cooldown_sec: float = 12.0,
        emergency_cooldown_sec: float = 1.5,
        emergency_repeat_sec: float = 6.0,
        emergency_max_m: float = 1.6,
        same_state_repeat_sec: float = 18.0,
        signature_ttl_sec: float = 4.0,
        walking_mode: str = "indoor",
    ) -> None:
        self.hazard_weights = dict(hazard_weights or DEFAULT_HAZARD_WEIGHTS)
        self.closeness_weights = dict(closeness_weights or DEFAULT_CLOSENESS_WEIGHTS)
        self.position_weights = dict(position_weights or DEFAULT_POSITION_WEIGHTS)
        self.default_hazard_weight = default_hazard_weight
        self.approaching_multiplier = approaching_multiplier

        self.global_cooldown_sec = global_cooldown_sec
        self.per_object_cooldown_sec = per_object_cooldown_sec
        self.emergency_cooldown_sec = emergency_cooldown_sec
        self.emergency_repeat_sec = emergency_repeat_sec
        self.emergency_max_m = emergency_max_m
        self.same_state_repeat_sec = same_state_repeat_sec
        self.signature_ttl_sec = signature_ttl_sec
        self.walking_mode = normalize_walking_mode(walking_mode)

        self._last_global_spoken_at: float = 0.0
        # key -> (last_spoken_at, last_sig, repeat_count)
        self._last_spoken_by_object: Dict[str, Tuple[float, str, int]] = {}
        self._last_state_signature: Optional[str] = None
        self._last_state_signature_at: float = 0.0
        self.repeated_announcements: int = 0

    def reset(self) -> None:
        """Reset cooldown and speech state."""
        self._last_global_spoken_at = 0.0
        self._last_spoken_by_object.clear()
        self._last_state_signature = None
        self._last_state_signature_at = 0.0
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
    def _zone_key(detection: Dict) -> str:
        label = str(detection.get("label", "object")).lower()
        return f"zone:{label}:{detection.get('position', '')}"

    @staticmethod
    def _state_signature(detection: Dict) -> str:
        return (
            f"{str(detection.get('label', '')).lower()}:"
            f"{detection.get('position', '')}:"
            f"{detection.get('distance', '')}"
        )

    def is_emergency(self, detection: Dict) -> bool:
        """A very close hazard directly ahead interrupts normal cooldowns."""
        if str(detection.get("distance", "")).lower() != "very close":
            return False
        if str(detection.get("position", "")).lower() != "ahead":
            return False
        if not is_walking_hazard(str(detection.get("label", "")), "indoor"):
            return False
        dist_m = detection.get("distance_m")
        if dist_m is not None and not bool(detection.get("approaching", False)):
            return float(dist_m) <= self.emergency_max_m
        return True

    def _prune_old_records(self, current_time: float) -> None:
        if len(self._last_spoken_by_object) <= 32:
            return
        cutoff = current_time - max(60.0, self.same_state_repeat_sec * 2.0)
        stale = [k for k, (ts, _, _) in self._last_spoken_by_object.items() if ts < cutoff]
        for k in stale:
            del self._last_spoken_by_object[k]

    def select_for_speech(
        self,
        detections: Optional[List[Dict]],
        now: Optional[float] = None,
        mode: Optional[str] = None,
    ) -> Optional[Dict]:
        """Select top hazard and apply clutter filtering, change-based gating, and backoff."""
        current_time = time.monotonic() if now is None else now
        active_mode = normalize_walking_mode(mode or self.walking_mode)
        if active_mode == "quiet":
            return None

        eligible = [
            det
            for det in (detections or [])
            if is_walking_hazard(str(det.get("label", "")), active_mode)
        ]
        top = self.selection(eligible)
        if top is None:
            if (current_time - self._last_state_signature_at) >= self.signature_ttl_sec:
                self._last_state_signature = None
            return None

        emergency = self.is_emergency(top)
        obj_key = self._object_key(top)
        zone_key = self._zone_key(top)
        sig = self._state_signature(top)

        obj_info = self._last_spoken_by_object.get(obj_key)
        zone_info = self._last_spoken_by_object.get(zone_key)

        if emergency:
            if (current_time - self._last_global_spoken_at) < self.emergency_cooldown_sec:
                return None

            # Prevent 1.2s endless looping on a stationary object that stays very close ahead.
            for info in (obj_info, zone_info):
                if info is None:
                    continue
                last_time, last_sig, repeat_count = info
                if last_sig == sig:
                    backoff = (
                        3.5
                        if top.get("approaching")
                        else min(12.0, self.emergency_repeat_sec * (1.5 ** min(2, repeat_count)))
                    )
                    if (current_time - last_time) < backoff:
                        return None
        else:
            if (current_time - self._last_global_spoken_at) < self.global_cooldown_sec:
                return None

            for info in (obj_info, zone_info):
                if info is None:
                    continue
                last_time, last_sig, _ = info
                if (current_time - last_time) < self.per_object_cooldown_sec:
                    # Allow early re-announce only if object moved closer to very close
                    if not (sig != last_sig and top.get("distance") == "very close"):
                        return None

            if (
                sig == self._last_state_signature
                and (current_time - self._last_state_signature_at) < self.same_state_repeat_sec
            ):
                return None

        is_repeat = sig == self._last_state_signature
        if is_repeat and not emergency:
            self.repeated_announcements += 1

        prev_count = 0
        if obj_info and obj_info[1] == sig:
            prev_count = obj_info[2] + 1
        elif zone_info and zone_info[1] == sig:
            prev_count = zone_info[2] + 1

        self._last_global_spoken_at = current_time
        self._last_spoken_by_object[obj_key] = (current_time, sig, prev_count)
        self._last_spoken_by_object[zone_key] = (current_time, sig, prev_count)
        self._last_state_signature = sig
        self._last_state_signature_at = current_time
        self._prune_old_records(current_time)

        top["emergency"] = emergency
        return top


# Backward-compatible alias for existing imports
decisionEngine = DecisionEngine
