"""Contract and geometric tests, independent of model weights/ROS/CUDA."""
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.segmentation import CITYSCAPES, ClassSchema, overlay
from semantic_mapping.fisheye import FisheyeRectifier
from semantic_mapping.projection import labels_for_points


def calibration():
    return dict(width=160, height=120, fx=90., fy=90., cx=80., cy=60.,
                k=np.zeros(4), T_cam_lidar=np.eye(4))


def test_cityscapes_mapping_preserves_agreed_ids():
    schema = ClassSchema()
    lut = schema.lookup(dict(enumerate(CITYSCAPES)))
    np.testing.assert_array_equal(lut, [3, 3, 1, 0, 0, 0, 0, 0, 2, 3, 0, 4, 4, 5, 5, 5, 5, 5, 5])
    assert lut.dtype == np.uint8


def test_mapping_is_by_name_not_numeric_order():
    lut = ClassSchema().lookup(dict(enumerate(reversed(CITYSCAPES))))
    assert lut[-1] == 3 and lut[0] == 5


def test_wrong_checkpoint_rejected():
    with pytest.raises(ValueError, match='Cityscapes'):
        ClassSchema().lookup({0: 'cat'})


def test_colors_are_rgb_and_unknown_is_gray():
    colors = ClassSchema().colorize(np.array([[0, 1, 2, 3, 4, 5]], dtype=np.uint8))
    np.testing.assert_array_equal(colors[0, 1], [230, 80, 60])
    np.testing.assert_array_equal(colors[0, 0], [128, 128, 128])


def test_labels_pass_directly_to_dennis():
    labels = np.zeros((120, 160), dtype=np.uint8)
    labels[60, 80] = 2
    points = np.array([[0., 0., 2.], [0., 0., -2.]])
    np.testing.assert_array_equal(labels_for_points(points, labels, calibration()), [2, 0])


def test_rectification_roundtrip_preserves_class_ids_and_location():
    rectifier = FisheyeRectifier(calibration())
    labels = np.zeros((120, 160), dtype=np.uint8)
    labels[40:80, 60:100] = 5
    rectified = cv2.remap(labels, rectifier.map_x, rectifier.map_y, cv2.INTER_NEAREST)
    restored = rectifier.restore_labels(rectified)
    assert restored.dtype == np.uint8 and restored.shape == labels.shape
    assert set(np.unique(restored)) <= {0, 5}
    assert restored[60, 80] == 5
    assert np.mean(restored[rectifier.valid] == labels[rectifier.valid]) > .98
    assert np.all(restored[~rectifier.valid] == 0)


def test_rectification_rejects_wrong_size():
    with pytest.raises(ValueError, match='dimensions'):
        FisheyeRectifier(calibration()).rectify(np.zeros((10, 10, 3), np.uint8))


def test_overlay_cannot_change_labels():
    rgb = np.zeros((3, 4, 3), np.uint8)
    labels = np.full((3, 4), 2, np.uint8)
    original = labels.copy()
    result = overlay(rgb, labels, ClassSchema())
    assert result.shape == rgb.shape
    np.testing.assert_array_equal(labels, original)
