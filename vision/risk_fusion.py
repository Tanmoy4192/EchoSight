"""Risk scoring helper for navigation path clearance."""

from typing import Dict


class RiskFusion:
    """Computes positional x distance risk for navigation decisions."""

    def __init__(self) -> None:
        self.distance_weight: Dict[str, int] = {
            "very close": 3,
            "near": 1,
            "close": 1,
            "far": 0,
        }
        self.position_weight: Dict[str, int] = {
            "ahead": 2,
            "left": 1,
            "right": 1,
        }

    def compute_risk(self, detection: Dict) -> int:
        """Return risk score for a single detection."""
        pos = detection.get("position")
        dist = detection.get("distance")

        if pos not in self.position_weight or dist not in self.distance_weight:
            return 0

        return self.distance_weight[dist] * self.position_weight[pos]
