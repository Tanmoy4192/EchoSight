"""False-detection filtering and N-frame temporal confirmation."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


@dataclass
class _CandidateTrack:
    label: str
    bbox: Tuple[int, int, int, int]
    hits: int = 1
    missed: int = 0


class DetectionFilter:
    """Filters noisy detections (e.g., hands/books detected as person).

    Applies:
      1. Class-specific confidence thresholds
      2. Minimum bounding-box pixel size and frame area ratio
      3. Class-specific aspect-ratio (height / width) bounds
      4. N-frame consecutive confirmation before a detection is emitted
    """

    def __init__(
        self,
        default_confidence: float = 0.45,
        class_confidence: Optional[Dict[str, float]] = None,
        min_box_area_ratio: float = 0.008,
        min_box_width_px: int = 16,
        min_box_height_px: int = 20,
        aspect_ratio_limits: Optional[Dict[str, Tuple[float, float]]] = None,
        confirmation_frames: int = 2,
        confirmation_iou_threshold: float = 0.25,
    ) -> None:
        self.default_confidence = default_confidence
        self.class_confidence = class_confidence or {"person": 0.58}
        self.min_box_area_ratio = min_box_area_ratio
        self.min_box_width_px = min_box_width_px
        self.min_box_height_px = min_box_height_px
        self.aspect_ratio_limits = aspect_ratio_limits or {"person": (0.85, 5.0)}
        self.confirmation_frames = max(1, confirmation_frames)
        self.confirmation_iou_threshold = confirmation_iou_threshold
        self._candidates: List[_CandidateTrack] = []
        self.rejected_counts: Dict[str, int] = {
            "confidence": 0,
            "size": 0,
            "aspect_ratio": 0,
            "unconfirmed": 0,
        }

    def reset(self) -> None:
        """Clear temporal confirmation history."""
        self._candidates.clear()

    def passes_static_checks(
        self,
        detection: Dict,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[bool, Optional[str]]:
        """Return (True, None) if detection passes confidence, size, and aspect checks."""
        label = str(detection.get("label", "")).lower()
        conf = float(detection.get("confidence", 0.0))
        bbox = detection.get("bbox")
        if not bbox or len(bbox) != 4:
            return False, "size"

        x1, y1, x2, y2 = bbox
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)

        min_conf = self.class_confidence.get(label, self.default_confidence)
        if conf < min_conf:
            return False, "confidence"

        if w < self.min_box_width_px or h < self.min_box_height_px:
            return False, "size"

        frame_area = max(1, frame_width * frame_height)
        if (w * h) / frame_area < self.min_box_area_ratio:
            return False, "size"

        if label in self.aspect_ratio_limits:
            min_ar, max_ar = self.aspect_ratio_limits[label]
            aspect_h_over_w = h / max(1, w)
            if aspect_h_over_w < min_ar or aspect_h_over_w > max_ar:
                return False, "aspect_ratio"

        return True, None

    def filter_frame(
        self,
        detections: List[Dict],
        frame_width: int,
        frame_height: int,
        apply_confirmation: bool = True,
    ) -> List[Dict]:
        """Filter raw detections for a single frame and enforce N-frame confirmation."""
        statically_valid: List[Dict] = []
        for det in detections:
            ok, reason = self.passes_static_checks(det, frame_width, frame_height)
            if ok:
                statically_valid.append(det)
            elif reason:
                self.rejected_counts[reason] = self.rejected_counts.get(reason, 0) + 1

        if not apply_confirmation or self.confirmation_frames <= 1:
            return statically_valid

        matched_candidate_indices = set()
        confirmed: List[Dict] = []

        for det in statically_valid:
            label = str(det["label"]).lower()
            bbox = tuple(det["bbox"])
            best_idx = -1
            best_iou = 0.0

            for idx, cand in enumerate(self._candidates):
                if idx in matched_candidate_indices or cand.label != label:
                    continue
                iou = compute_iou(bbox, cand.bbox)
                if iou >= self.confirmation_iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0:
                matched_candidate_indices.add(best_idx)
                cand = self._candidates[best_idx]
                cand.bbox = bbox
                cand.hits += 1
                cand.missed = 0
                hits = cand.hits
            else:
                new_cand = _CandidateTrack(label=label, bbox=bbox, hits=1, missed=0)
                self._candidates.append(new_cand)
                matched_candidate_indices.add(len(self._candidates) - 1)
                hits = 1

            if hits >= self.confirmation_frames:
                confirmed.append(det)
            else:
                self.rejected_counts["unconfirmed"] += 1

        # Age unmatched candidates and prune stale ones
        surviving: List[_CandidateTrack] = []
        for idx, cand in enumerate(self._candidates):
            if idx not in matched_candidate_indices:
                cand.missed += 1
            if cand.missed <= 1:
                surviving.append(cand)
        self._candidates = surviving

        return confirmed
