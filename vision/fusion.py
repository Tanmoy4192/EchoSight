"""Spatial zone classification (left / ahead / right)."""

from typing import Optional, Sequence


class Fusion:
    """Maps a bounding box's horizontal center to left, ahead, or right."""

    def __init__(
        self,
        frame_width: int,
        left_boundary_ratio: float = 0.35,
        right_boundary_ratio: float = 0.65,
    ) -> None:
        if frame_width <= 0:
            raise ValueError("frame_width must be positive.")
        if not (0.0 < left_boundary_ratio < right_boundary_ratio < 1.0):
            raise ValueError("Boundary ratios must satisfy 0 < left < right < 1.")

        self.frame_width = frame_width
        self.left_boundary = frame_width * left_boundary_ratio
        self.right_boundary = frame_width * right_boundary_ratio

    def get_position(self, bbox: Optional[Sequence[float]]) -> Optional[str]:
        """Return one of 'left', 'ahead', 'right', or None for invalid input."""
        if bbox is None or len(bbox) != 4:
            return None

        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2.0

        if center_x < self.left_boundary:
            return "left"
        if center_x <= self.right_boundary:
            return "ahead"
        return "right"
