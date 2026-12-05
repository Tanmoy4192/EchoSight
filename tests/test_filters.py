from vision.filters import DetectionFilter, compute_iou


def test_compute_iou():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    iou = compute_iou((0, 0, 10, 10), (5, 0, 15, 10))
    assert abs(iou - (50.0 / 150.0)) < 1e-6


def test_filter_rejects_hand_like_person_aspect_ratio():
    filt = DetectionFilter(
        default_confidence=0.45,
        class_confidence={"person": 0.58},
        min_box_area_ratio=0.008,
        aspect_ratio_limits={"person": (0.85, 5.0)},
        confirmation_frames=1,
    )
    # Wide horizontal hand/book misclassified as person (w=200, h=60 -> ar=0.30)
    hand_det = [{"label": "person", "bbox": (100, 100, 300, 160), "confidence": 0.72}]
    assert filt.filter_frame(hand_det, frame_width=480, frame_height=360) == []

    # Low confidence person
    weak_person = [{"label": "person", "bbox": (100, 50, 180, 260), "confidence": 0.51}]
    assert filt.filter_frame(weak_person, frame_width=480, frame_height=360) == []

    # Valid standing person (w=80, h=210 -> ar=2.625, conf=0.80)
    valid_person = [{"label": "person", "bbox": (100, 50, 180, 260), "confidence": 0.80}]
    assert len(filt.filter_frame(valid_person, frame_width=480, frame_height=360)) == 1


def test_filter_n_frame_confirmation_suppresses_flicker():
    filt = DetectionFilter(
        confirmation_frames=3,
        min_box_area_ratio=0.005,
        aspect_ratio_limits={"person": (0.8, 5.0)},
    )
    det = [{"label": "person", "bbox": (100, 50, 180, 250), "confidence": 0.85}]

    assert filt.filter_frame(det, 480, 360) == []  # frame 1
    assert filt.filter_frame(det, 480, 360) == []  # frame 2
    confirmed = filt.filter_frame(det, 480, 360)   # frame 3
    assert len(confirmed) == 1
