"""Spatial zone classification (left / ahead / right) with optional per-track hysteresis."""

from typing import Dict, Optional, Sequence


class Fusion:
    """Maps a bounding box's horizontal center to left, ahead, or right."""

    def __init__(
        self,
        frame_width: int,
        left_boundary_ratio: float = 0.35,
        right_boundary_ratio: float = 0.65,
        hysteresis_ratio: float = 0.04,
    ) -> None:
        if frame_width <= 0:
            raise ValueError("frame_width must be positive.")
        if not (0.0 < left_boundary_ratio < right_boundary_ratio < 1.0):
            raise ValueError("Boundary ratios must satisfy 0 < left < right < 1.")

        self.frame_width = frame_width
        self.left_boundary = frame_width * left_boundary_ratio
        self.right_boundary = frame_width * right_boundary_ratio
        self.hysteresis_px = max(0.0, frame_width * hysteresis_ratio)
        self._last_zone_by_track: Dict[int, str] = {}

    def reset(self) -> None:
        self._last_zone_by_track.clear()

    def get_position(
        self,
        bbox: Optional[Sequence[float]],
        track_id: Optional[int] = None,
    ) -> Optional[str]:
        """Return one of 'left', 'ahead', 'right', or None for invalid input."""
        if bbox is None or len(bbox) != 4:
            return None

        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2.0

        prev_zone = self._last_zone_by_track.get(track_id) if track_id is not None else None
        h = self.hysteresis_px if prev_zone is not None else 0.0

        if prev_zone == "left":
            zone = "left" if center_x < (self.left_boundary + h) else (
                "ahead" if center_x <= self.right_boundary else "right"
            )
        elif prev_zone == "ahead":
            if center_x < (self.left_boundary - h):
                zone = "left"
            elif center_x > (self.right_boundary + h):
                zone = "right"
            else:
                zone = "ahead"
        elif prev_zone == "right":
            zone = "right" if center_x > (self.right_boundary - h) else (
                "ahead" if center_x >= self.left_boundary else "left"
            )
        else:
            if center_x < self.left_boundary:
                zone = "left"
            elif center_x <= self.right_boundary:
                zone = "ahead"
            else:
                zone = "right"

        if track_id is not None:
            if len(self._last_zone_by_track) > 128:
                self._last_zone_by_track.clear()
            self._last_zone_by_track[track_id] = zone

        return zone
