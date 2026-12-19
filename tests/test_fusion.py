import pytest

from vision.fusion import Fusion


def test_fusion_zones():
    fusion = Fusion(frame_width=1000)
    assert fusion.get_position((50, 10, 150, 100)) == "left"
    assert fusion.get_position((400, 10, 600, 100)) == "ahead"
    assert fusion.get_position((700, 10, 900, 100)) == "right"


def test_fusion_boundary_edges():
    fusion = Fusion(frame_width=100, left_boundary_ratio=0.35, right_boundary_ratio=0.65)
    # center_x = 34.5 -> left
    assert fusion.get_position((30, 0, 39, 10)) == "left"
    # center_x = 35.0 -> ahead (inclusive)
    assert fusion.get_position((30, 0, 40, 10)) == "ahead"
    # center_x = 65.0 -> ahead (inclusive)
    assert fusion.get_position((60, 0, 70, 10)) == "ahead"
    # center_x = 65.5 -> right
    assert fusion.get_position((61, 0, 70, 10)) == "right"


def test_fusion_invalid_inputs():
    fusion = Fusion(frame_width=640)
    assert fusion.get_position(None) is None
    assert fusion.get_position((10, 20)) is None

    with pytest.raises(ValueError):
        Fusion(frame_width=0)
    with pytest.raises(ValueError):
        Fusion(frame_width=640, left_boundary_ratio=0.7, right_boundary_ratio=0.3)


def test_fusion_hysteresis_prevents_boundary_oscillation():
    fusion = Fusion(frame_width=100, left_boundary_ratio=0.35, right_boundary_ratio=0.65, hysteresis_ratio=0.04)
    # First seen clearly on left (center 30)
    assert fusion.get_position((25, 0, 35, 10), track_id=7) == "left"
    # Small jitter across 35.0 to 36.5 stays 'left' within 4px hysteresis band
    assert fusion.get_position((31, 0, 42, 10), track_id=7) == "left"
    # Moving well into ahead (center 42) transitions to 'ahead'
    assert fusion.get_position((37, 0, 47, 10), track_id=7) == "ahead"
