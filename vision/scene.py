"""Human-friendly scene and navigation description builder."""

from typing import Dict, List, Optional


class SceneDescriber:
    """Formats detections and navigation actions into concise English alerts."""

    def describe(self, detection: Optional[Dict]) -> Optional[str]:
        if not detection:
            return None

        label = detection["label"]
        pos = detection.get("position", "ahead")
        dist = detection.get("distance", "near")
        if dist == "close":
            dist = "near"

        if dist == "very close" and pos == "ahead":
            return f"Warning. {label} very close ahead"

        if dist in {"very close", "near"}:
            return f"{label}, {pos}, {dist}"

        if dist == "far" and pos == "ahead" and detection.get("approaching"):
            return f"{label} approaching ahead"

        return None

    def describe_object(self, detection: Optional[Dict]) -> Optional[str]:
        return self.describe(detection)

    def describe_navigation(self, action: Optional[str]) -> Optional[str]:
        mapping = {
            "move_left": "Move slightly left",
            "move_right": "Move slightly right",
            "move_forward": "Move forward",
            "move_backward": "Move backward",
            "stop": "Stop now",
        }
        return mapping.get(action)

    def describe_full_scene(self, detections: List[Dict], max_items: int = 4) -> str:
        """Build an on-demand summary of up to max_items visible objects."""
        if not detections:
            return "No clear obstacles detected in front of you."

        ordered = sorted(
            detections,
            key=lambda d: (
                0 if d.get("distance") == "very close" else 1 if d.get("distance") in {"near", "close"} else 2,
                0 if d.get("position") == "ahead" else 1,
            ),
        )
        parts = []
        for det in ordered[:max_items]:
            dist = det.get("distance", "near")
            if dist == "close":
                dist = "near"
            parts.append(f"{det['label']} {det.get('position', 'ahead')}, {dist}")
        return "In front of you: " + "; ".join(parts) + "."
