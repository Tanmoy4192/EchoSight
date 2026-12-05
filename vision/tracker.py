"""Lightweight IoU multi-object tracker with approaching-motion detection."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from vision.filters import compute_iou


@dataclass
class _TrackState:
    track_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    misses: int = 0
    age_frames: int = 1
    area_history: Deque[float] = field(default_factory=lambda: deque(maxlen=6))


class SimpleTracker:
    """Assigns stable IDs across frames and detects approaching objects."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_misses: int = 4,
        history_length: int = 6,
        approaching_growth_threshold: float = 1.12,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.history_length = max(2, history_length)
        self.approaching_growth_threshold = approaching_growth_threshold
        self._next_id = 1
        self._tracks: Dict[int, _TrackState] = {}

    def reset(self) -> None:
        """Reset all active tracks."""
        self._tracks.clear()
        self._next_id = 1

    @staticmethod
    def _box_area(bbox: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        return float(max(1, x2 - x1) * max(1, y2 - y1))

    def _is_approaching(self, area_history: Deque[float]) -> Tuple[bool, float]:
        if len(area_history) < 3:
            return False, 1.0
        half = len(area_history) // 2
        older_avg = sum(list(area_history)[:half]) / max(1, half)
        recent_items = list(area_history)[half:]
        recent_avg = sum(recent_items) / max(1, len(recent_items))
        growth = recent_avg / max(1.0, older_avg)
        return growth >= self.approaching_growth_threshold, round(growth, 3)

    def update(self, detections: List[Dict]) -> List[Dict]:
        """Update tracks with current frame detections and return enriched detections."""
        matched_track_ids = set()
        updated_detections: List[Dict] = []

        for det in detections:
            label = str(det["label"]).lower()
            bbox = tuple(int(v) for v in det["bbox"])
            area = self._box_area(bbox)

            best_track_id: Optional[int] = None
            best_iou = 0.0

            for tid, state in self._tracks.items():
                if tid in matched_track_ids or state.label != label:
                    continue
                iou = compute_iou(bbox, state.bbox)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_track_id = tid

            if best_track_id is not None:
                state = self._tracks[best_track_id]
                state.bbox = bbox
                state.misses = 0
                state.age_frames += 1
                state.area_history.append(area)
                matched_track_ids.add(best_track_id)
            else:
                best_track_id = self._next_id
                self._next_id += 1
                history: Deque[float] = deque(maxlen=self.history_length)
                history.append(area)
                state = _TrackState(
                    track_id=best_track_id,
                    label=label,
                    bbox=bbox,
                    misses=0,
                    age_frames=1,
                    area_history=history,
                )
                self._tracks[best_track_id] = state
                matched_track_ids.add(best_track_id)

            approaching, growth_ratio = self._is_approaching(state.area_history)
            enriched = dict(det)
            enriched["track_id"] = best_track_id
            enriched["age_frames"] = state.age_frames
            enriched["approaching"] = approaching
            enriched["area_growth"] = growth_ratio
            updated_detections.append(enriched)

        # Age unmatched tracks and prune expired ones
        stale_ids = []
        for tid, state in self._tracks.items():
            if tid not in matched_track_ids:
                state.misses += 1
                if state.misses > self.max_misses:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

        return updated_detections
