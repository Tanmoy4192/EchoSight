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
