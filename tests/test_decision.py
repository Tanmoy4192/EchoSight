from vision.decision import DecisionEngine
from vision.tracker import SimpleTracker


def test_priority_scoring_prefers_closer_ahead_approaching_hazard():
    engine = DecisionEngine()
    detections = [
        {"track_id": 1, "label": "bottle", "position": "left", "distance": "near", "approaching": False},
        {"track_id": 2, "label": "person", "position": "ahead", "distance": "near", "approaching": False},
        {"track_id": 3, "label": "car", "position": "ahead", "distance": "very close", "approaching": True},
    ]
    top = engine.selection(detections)
    assert top is not None
    assert top["label"] == "car"
    assert top["track_id"] == 3


def test_cooldowns_and_emergency_interrupt():
    engine = DecisionEngine(
        global_cooldown_sec=2.0,
        per_object_cooldown_sec=8.0,
        emergency_cooldown_sec=1.0,
    )
    chair_near = [{"track_id": 1, "label": "chair", "position": "left", "distance": "near", "approaching": False}]
    person_near = [{"track_id": 2, "label": "person", "position": "right", "distance": "near", "approaching": False}]
    car_emergency = [{"track_id": 3, "label": "car", "position": "ahead", "distance": "very close", "approaching": True}]

    # First announcement succeeds at t=10.0
    assert engine.select_for_speech(chair_near, now=10.0) is not None
    # Within global 2.0s cooldown at t=11.0 -> suppressed
    assert engine.select_for_speech(person_near, now=11.0) is None
    # Emergency very close ahead at t=11.2 -> interrupts global 2.0s cooldown (>1.0s emergency cooldown)
    urgent = engine.select_for_speech(car_emergency, now=11.2)
    assert urgent is not None
    assert urgent["emergency"] is True

    # After global cooldown passes, unchanged chair within per-object 8s cooldown is suppressed
    assert engine.select_for_speech(chair_near, now=14.0) is None
    # After per-object cooldown passes (with another item breaking same-signature lock)
    assert engine.select_for_speech(person_near, now=15.0) is not None
    assert engine.select_for_speech(chair_near, now=19.5) is not None


def test_tracker_assigns_stable_ids_and_detects_approaching():
    tracker = SimpleTracker(iou_threshold=0.25, history_length=4, approaching_growth_threshold=1.15)
    boxes = [
        (100, 100, 150, 200),  # area 5000
        (95, 95, 160, 215),    # area 7800
        (90, 90, 175, 235),    # area 12325
        (85, 85, 190, 255),    # area 17850
    ]
    ids = []
    last_out = []
    for b in boxes:
        last_out = tracker.update([{"label": "person", "bbox": b, "confidence": 0.9}])
        ids.append(last_out[0]["track_id"])

    assert len(set(ids)) == 1
    assert last_out[0]["approaching"] is True
    assert last_out[0]["area_growth"] > 1.15


def test_stationary_emergency_backoff_clutter_and_track_churn():
    engine = DecisionEngine(
        global_cooldown_sec=3.0,
        per_object_cooldown_sec=12.0,
        emergency_cooldown_sec=1.5,
        emergency_repeat_sec=6.0,
        emergency_max_m=1.6,
        same_state_repeat_sec=18.0,
        signature_ttl_sec=4.0,
    )

    # Tabletop clutter must never trigger automatic walking alerts
    clutter = [
        {"track_id": 10, "label": "cell phone", "position": "ahead", "distance": "very close", "distance_m": 0.6, "approaching": False},
        {"track_id": 11, "label": "laptop", "position": "ahead", "distance": "very close", "distance_m": 0.8, "approaching": False},
    ]
    assert engine.select_for_speech(clutter, now=1.0) is None

    # Stationary emergency chair over 15s (30 frames @ 0.5s) should back off, not loop every 1.2s
    chair_emg = [
        {"track_id": 1, "label": "chair", "position": "ahead", "distance": "very close", "distance_m": 1.2, "approaching": False}
    ]
    emitted_times = []
    for step in range(30):
        t = 10.0 + step * 0.5
        # Simulate a 1-frame detector miss at step 4 and track_id churn (1 -> 2) at step 6
        if step == 4:
            res = engine.select_for_speech([], now=t)
        else:
            item = dict(chair_emg[0])
            if step >= 6:
                item["track_id"] = 2
            res = engine.select_for_speech([item], now=t)
        if res is not None:
            emitted_times.append(t)

    assert len(emitted_times) <= 3
    assert emitted_times[0] == 10.0
    assert emitted_times[1] - emitted_times[0] >= 6.0

    # Quiet and outdoor mode filtering
    assert engine.select_for_speech(chair_emg, now=40.0, mode="quiet") is None
    assert engine.select_for_speech(chair_emg, now=41.0, mode="outdoor") is None
