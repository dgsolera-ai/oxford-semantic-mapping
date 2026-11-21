"""Tests de la Parte 2 (proyeccion camara-LiDAR).

Se ejecutan (dentro del contenedor, desde la carpeta del repositorio) con:
  python3 -m pytest semantic_mapping/test/test_projection.py -v

No necesitan la bag ni la carpeta data/: usan puntos y calibraciones inventadas
(y la calibracion real de la camara delantera, copiada aqui abajo).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semantic_mapping.projection import labels_for_points, lidar_to_camera, project_points  # noqa: E402


def simple_calib(T=None):
    """Calibracion de juguete: la camara en el mismo sitio que el LiDAR, sin girar,
    sin distorsion, y el centro optico justo en el centro de la foto."""
    return {
        'T_cam_lidar': np.eye(4) if T is None else T,
        'fx': 700.0, 'fy': 700.0, 'cx': 720.0, 'cy': 540.0,
        'k': np.zeros(4),
        'width': 1440, 'height': 1080,
    }


def real_front_calib():
    """Calibracion real de la camara delantera (cam0) de Oxford Spires."""
    return {
        'T_cam_lidar': np.array([
            [0.009769443369467168, 0.9999460020163569, 0.0035427429705001123, 0.00035060884033447846],
            [0.007671197638838445, 0.003467861351881818, -0.9999645627043141, -0.079574053851818],
            [-0.9999228523756403, 0.009796274248324188, -0.007636904334543504, -0.053826061545697405],
            [0.0, 0.0, 0.0, 1.0]]),
        'fx': 698.1692094914263, 'fy': 698.5147584873237,
        'cx': 712.7646767255006, 'cy': 560.5751284820508,
        'k': np.array([-0.04114225009462773, -0.002421765984053725,
                       0.003400355152679783, -0.0018518822347983275]),
        'width': 1440, 'height': 1080,
    }


def test_traslacion_se_suma():
    """Si la camara esta desplazada (sin girar), al punto solo se le suma ese desplazamiento."""
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    out = lidar_to_camera(np.array([[0.0, 0.0, 0.0]]), simple_calib(T))
    assert np.allclose(out, [[1.0, 2.0, 3.0]])


def test_punto_de_frente_cae_en_el_centro():
    """Un punto justo delante de la camara cae en el centro optico (cx, cy)."""
    uv, valid = project_points(np.array([[0.0, 0.0, 5.0]]), simple_calib())
    assert valid[0]
    assert np.allclose(uv[0], [720.0, 540.0])


def test_punto_detras_se_descarta():
    """Un punto detras de la camara (Z negativa) no puede verse."""
    _, valid = project_points(np.array([[0.0, 0.0, -5.0]]), simple_calib())
    assert not valid[0]


def test_punto_fuera_de_la_foto_se_descarta():
    """Un punto delante pero muy hacia un lado cae fuera de los 1440 px de ancho."""
    _, valid = project_points(np.array([[100.0, 0.0, 1.0]]), simple_calib())
    assert not valid[0]


def test_igual_que_opencv_con_la_calibracion_real():
    """Nuestra formula del ojo de pez da el mismo pixel que cv2.fisheye.projectPoints."""
    calib = real_front_calib()
    rng = np.random.default_rng(0)
    points = rng.uniform(-30, 30, size=(5000, 3))      # puntos al azar alrededor del LiDAR
    uv, valid = project_points(points, calib)
    assert valid.sum() > 100                            # que al menos algunos caigan en la foto

    T = calib['T_cam_lidar']
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    tvec = T[:3, 3].reshape(3, 1).copy()
    K = np.array([[calib['fx'], 0, calib['cx']], [0, calib['fy'], calib['cy']], [0, 0, 1]])
    uv_cv, _ = cv2.fisheye.projectPoints(points[valid].reshape(-1, 1, 3), rvec, tvec, K,
                                         calib['k'].reshape(4, 1))
    assert np.allclose(uv[valid], uv_cv.reshape(-1, 2), atol=1e-6)


def test_clase_de_cada_punto():
    """Cada punto coge la clase del pixel donde cae; si no cae en la foto, clase 0."""
    label_image = np.zeros((1080, 1440), dtype=np.uint8)
    label_image[:540] = 1          # mitad de arriba: clase 1 (por ejemplo, edificio)
    label_image[540:] = 3          # mitad de abajo: clase 3 (por ejemplo, suelo)
    points = np.array([
        [0.0, -1.0, 5.0],          # un poco hacia arriba (Y negativa = arriba)  -> clase 1
        [0.0, 1.0, 5.0],           # un poco hacia abajo                         -> clase 3
        [0.0, 0.0, -5.0],          # detras de la camara                         -> clase 0
    ])
    labels = labels_for_points(points, label_image, simple_calib())
    assert labels.tolist() == [1, 3, 0]
