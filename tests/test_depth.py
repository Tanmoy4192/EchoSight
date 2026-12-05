from vision.depth import DepthEstimator, calibrate_focal_length, compute_latency_aware_threshold_m


def test_latency_aware_and_approaching_threshold():
    # Walking 1.3 m/s, 0.8s latency + 1.2s reaction = 2.6m base alert
    t_steady = compute_latency_aware_threshold_m(
        base_very_close_m=1.5,
        walking_speed_mps=1.3,
        system_latency_sec=0.8,
        reaction_time_sec=1.2,
        approaching=False,
    )
    t_approaching = compute_latency_aware_threshold_m(
        base_very_close_m=1.5,
        walking_speed_mps=1.3,
        system_latency_sec=0.8,
        reaction_time_sec=1.2,
        approaching=True,
        approaching_lead_m=0.7,
    )
    assert t_steady == 2.6
    assert t_approaching == 3.3

    depth = DepthEstimator(
        frame_height=360,
        frame_width=480,
        use_latency_aware_thresholds=True,
    )
    assert depth.bucket_from_meters(2.8, approaching=False) == "near"
    assert depth.bucket_from_meters(2.8, approaching=True) == "very close"


def test_calibrate_focal_length_and_distance():
    # At 2.0m, a 1.65m person has height 297px when f = 360px
    f = calibrate_focal_length(measured_distance_m=2.0, known_height_m=1.65, box_height_px=297.0)
    assert abs(f - 360.0) < 0.01

    depth = DepthEstimator(frame_height=360, frame_width=480, focal_length_px=360.0)
    est_m = depth.estimate_meters((100, 20, 200, 317), "person", track_id=1)
    assert abs(est_m - 2.0) < 0.05
    assert depth.bucket_from_meters(est_m) == "near"


def test_depth_per_track_isolation():
    depth = DepthEstimator(frame_height=360, frame_width=480, focal_length_px=360.0, window_size=5)
    # Track 1 is a very close person (box_h = 396px -> ~1.5m)
    d1 = depth.estimate((10, 0, 110, 396), "person", track_id=1)
    # Track 2 is a far bottle (box_h = 20px -> 0.25*360/20 = 4.5m)
    d2 = depth.estimate((200, 100, 220, 120), "bottle", track_id=2)
    # Track 1 should not be pulled toward Track 2's 4.5m distance
    d1_again = depth.estimate((10, 0, 110, 396), "person", track_id=1)

    assert d1 == "very close"
    assert d2 == "far"
    assert d1_again == "very close"
