"""Pruebas de la Parte 2. Se ejecutan con: colcon test --packages-select semantic_mapping"""
import numpy as np
import pytest

from semantic_mapping import projection


@pytest.mark.skip(reason='Pendiente de implementar project_points (Parte 2)')
def test_point_in_front_lands_inside_image():
    points = np.array([[0.0, 0.0, 5.0]])
    calib = projection.load_calibration('')
    uv, valid = projection.project_points(points, calib)
    assert valid[0]
