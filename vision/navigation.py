"""Navigation direction advisor with clutter filtering, debouncing, and cooldown."""

import time
from typing import Dict, List, Optional

from vision.decision import is_walking_hazard, normalize_walking_mode
from vision.risk_fusion import RiskFusion


class NavigationEngine:
    """Recommends moving left/right or stopping when the center path is blocked."""

    def __init__(
        self,
        cooldown_sec: float = 5.0,
        confirm_frames: int = 2,
        clear_ttl_sec: float = 3.0,
    ) -> None:
        self.risk_fusion = RiskFusion()
        self.cooldown_sec = cooldown_sec
        self.confirm_frames = max(1, confirm_frames)
        self.clear_ttl_sec = clear_ttl_sec

        self._candidate_action: Optional[str] = None
        self._candidate_streak: int = 0
        self._last_spoken_action: Optional[str] = None
        self._last_spoken_at: float = 0.0
        self._last_seen_at: float = 0.0

    def reset(self) -> None:
        self._candidate_action = None
        self._candidate_streak = 0
        self._last_spoken_action = None
        self._last_spoken_at = 0.0
        self._last_seen_at = 0.0

    def decide(
        self,
        detections: Optional[List[Dict]],
        mode: str = "indoor",
    ) -> Optional[str]:
        """Return raw navigation recommendation ('move_left', 'move_right', 'stop', or None)."""
        active_mode = normalize_walking_mode(mode)
        if not detections or active_mode == "quiet":
            return None

        risk = {"left": 0, "ahead": 0, "right": 0}

        for det in detections:
            if not is_walking_hazard(str(det.get("label", "")), active_mode):
                continue
            pos = det.get("position")
            if pos not in risk:
                continue
            risk[pos] += self.risk_fusion.compute_risk(det)

        if risk["ahead"] >= 4:
            if risk["left"] < risk["right"]:
                return "move_left"
            if risk["right"] < risk["left"]:
                return "move_right"
            return "stop"

        return None

    def decide_for_speech(
        self,
        detections: Optional[List[Dict]],
        now: Optional[float] = None,
        mode: str = "indoor",
    ) -> Optional[str]:
        """Return debounced, cooldown-gated navigation action or None."""
        current_time = time.monotonic() if now is None else now
        action = self.decide(detections, mode=mode)

        if action is None:
            self._candidate_action = None
            self._candidate_streak = 0
            if (current_time - self._last_seen_at) >= self.clear_ttl_sec:
                self._last_spoken_action = None
            return None

        self._last_seen_at = current_time
        if action == self._candidate_action:
            self._candidate_streak += 1
        else:
            self._candidate_action = action
            self._candidate_streak = 1

        if self._candidate_streak < self.confirm_frames:
            return None

        if action == self._last_spoken_action and (current_time - self._last_spoken_at) < self.cooldown_sec * 2.0:
            return None

        if (current_time - self._last_spoken_at) < self.cooldown_sec:
            return None

        self._last_spoken_action = action
        self._last_spoken_at = current_time
        return action
