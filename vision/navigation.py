"""Navigation direction advisor based on aggregated spatial risk."""

from typing import Dict, List, Optional

from vision.risk_fusion import RiskFusion


class NavigationEngine:
    """Recommends moving left/right or stopping when the center path is blocked."""

    def __init__(self) -> None:
        self.risk_fusion = RiskFusion()

    def decide(self, detections: Optional[List[Dict]]) -> Optional[str]:
        """Return 'move_left', 'move_right', 'stop', or None."""
        if not detections:
            return None

        risk = {"left": 0, "ahead": 0, "right": 0}

        for det in detections:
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
