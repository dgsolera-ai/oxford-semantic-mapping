"""Tests de la Parte 3 (transformaciones, etiquetado con compensación de movimiento
y mapa de vóxeles con votación).

Se ejecutan (dentro del contenedor, desde la carpeta del repositorio) con:
  python3 -m pytest semantic_mapping/test/test_mapping.py -v

No necesitan ROS, la bag ni la carpeta data/: solo numpy y yaml.
"""
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semantic_mapping import geometry  # noqa: E402
from semantic_mapping.voxel_map import VoxelVoteMap, write_ply  # noqa: E402


def simple_calib():
    """Cámara de juguete en el origen del LiDAR mirando a +X del LiDAR, sin distorsión.

    Frame cámara: Z delante, X derecha, Y abajo. LiDAR: X delante, Y izquierda, Z arriba.
    """
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    return {'T_cam_lidar': T, 'fx': 500.0, 'fy': 500.0, 'cx': 320.0, 'cy': 240.0,
            'k': np.zeros(4), 'width': 640, 'height': 480}


def yaw(theta, t=(0, 0, 0)):
    return geometry.make_transform(t, (0, 0, np.sin(theta / 2), np.cos(theta / 2)))


# ------------------------------------------------------------------ geometría
def test_quat_identity_and_yaw():
    assert np.allclose(geometry.quat_to_matrix(0, 0, 0, 1), np.eye(3))
    R = geometry.quat_to_matrix(0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4))   # 90º en Z
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])


def test_invert_and_apply():
    T = geometry.make_transform((1, 2, 3), (0.1, -0.3, 0.2, 0.9))
    pts = np.random.default_rng(0).normal(size=(50, 3))
    assert np.allclose(geometry.apply(geometry.invert(T), geometry.apply(T, pts)), pts)
    assert np.allclose(geometry.invert(T) @ T, np.eye(4))


def test_transform_msg_to_matrix():
    class V:
        def __init__(self, **kw):
            self.__dict__.update(kw)
    msg = V(translation=V(x=1.0, y=0.0, z=0.5), rotation=V(x=0.0, y=0.0, z=1.0, w=0.0))
    T = geometry.transform_msg_to_matrix(msg)
    assert np.allclose(geometry.apply(T, np.array([[1.0, 0, 0]])), [[0, 0, 0.5]])


def test_base_to_lidar_from_sensor_yaml(tmp_path):
    # Mismo valor que sensor.yaml de Oxford Spires: LiDAR 12,4 cm sobre la base, girado 180º
    (tmp_path / 'sensor.yaml').write_text(
        'sensor:\n  T_base_lidar_t_xyz_q_xyzw: [0.0, 0.0, 0.124, 0.0, 0.0, 1.0, 0.0]\n')
    T_base_lidar = geometry.load_base_to_lidar(str(tmp_path))
    # Un punto 1 m delante del LiDAR está 1 m detrás de la base y 12,4 cm más arriba
    assert np.allclose(geometry.apply(T_base_lidar, np.array([[1.0, 0, 0]])), [[-1, 0, 0.124]])


# ------------------------------------------------ etiquetado + compensación
def test_label_cloud_static():
    calib = simple_calib()
    image = np.zeros((480, 640), np.uint8)
    image[:, 320:] = 2          # mitad derecha de la foto = vegetación
    image[:, :320] = 1          # mitad izquierda = edificio
    pts = np.array([[10, 2, 0], [10, -2, 0], [-10, 0, 0]], float)   # izq., der., detrás
    I = np.eye(4)
    pts_map, labels, observed = geometry.label_cloud(pts, I, I, I, image, calib)
    assert np.allclose(pts_map, pts)
    assert observed.tolist() == [True, True, False]
    assert labels.tolist() == [1, 2, 0]


def test_label_cloud_uses_pose_at_image_time():
    """Entre la nube y la foto el sensor gira 20º: sin compensar, el punto cae en
    la otra mitad de la imagen y se etiqueta mal."""
    calib = simple_calib()
    image = np.zeros((480, 640), np.uint8)
    image[:, 320:] = 2
    image[:, :320] = 1
    T_map_cloud = np.eye(4)
    T_map_cloud_img = yaw(np.radians(20))       # en t_img el sensor ya ha girado a la izq.
    # Punto 10º a la izquierda visto en t_nube -> 10º a la derecha visto en t_img
    p = np.array([[10 * np.cos(np.radians(10)), 10 * np.sin(np.radians(10)), 0]])
    _, compensated, _ = geometry.label_cloud(p, T_map_cloud, T_map_cloud_img, np.eye(4), image, calib)
    _, naive, _ = geometry.label_cloud(p, T_map_cloud, T_map_cloud, np.eye(4), image, calib)
    assert compensated.tolist() == [2]
    assert naive.tolist() == [1]


def test_label_cloud_applies_extrinsic():
    """La nube viene en el frame base (rko_lio) y el LiDAR está girado 180º respecto a él."""
    calib = simple_calib()
    image = np.full((480, 640), 3, np.uint8)
    T_base_lidar = geometry.make_transform((0, 0, 0.124), (0, 0, 1, 0))
    T_lidar_base = geometry.invert(T_base_lidar)
    front_of_lidar = np.array([[-10.0, 0, 0.124]])   # en coordenadas de la base
    _, labels, observed = geometry.label_cloud(front_of_lidar, np.eye(4), np.eye(4),
                                               T_lidar_base, image, calib)
    assert observed.tolist() == [True] and labels.tolist() == [3]


# --------------------------------------------------------- mapa de vóxeles
def test_voxel_map_merges_points_in_same_voxel():
    m = VoxelVoteMap(0.5, 6)
    pts = np.array([[0.1, 0.1, 0.1], [0.2, 0.3, 0.4], [1.1, 0.0, 0.0]])
    m.integrate(pts, np.array([1, 1, 2]), np.ones(3, bool))
    assert len(m) == 2
    centroids = m.centroids()
    assert np.allclose(sorted(centroids[:, 0]), [0.15, 1.1])


def test_voxel_map_majority_vote_across_scans():
    m = VoxelVoteMap(0.1, 6)
    p = np.array([[1.0, 2.0, 3.0]])
    for label in [1, 1, 2, 1, 4]:            # una vista mala no cambia la clase
        m.integrate(p, np.array([label]), np.array([True]))
    assert len(m) == 1
    assert m.labels().tolist() == [1]
    assert m.vote_counts()[0].tolist() == [0, 3, 1, 0, 1, 0]
    assert m.confidence()[0] == pytest.approx(0.6)


def test_unobserved_points_add_geometry_but_no_votes():
    m = VoxelVoteMap(0.1, 6)
    m.integrate(np.array([[0.0, 0, 0], [5.0, 0, 0]]), np.array([2, 2]), np.array([True, False]))
    assert len(m) == 2
    assert sorted(m.total_votes().tolist()) == [0, 1]
    pts, labels, _ = m.select(include_unlabeled=False)
    assert len(pts) == 1 and labels.tolist() == [2]
    assert len(m.select(include_unlabeled=True)[0]) == 2


def test_min_votes_and_invalid_labels():
    m = VoxelVoteMap(0.1, 6)
    m.integrate(np.array([[0.0, 0, 0], [0.01, 0, 0], [3.0, 0, 0]]),
                np.array([5, 5, 200]), np.ones(3, bool))       # 200: clase inexistente
    assert m.labels(min_votes=2).tolist() == [5, 0]
    assert m.total_votes().tolist() == [2, 0]


def test_voxel_map_grows_and_handles_negative_coordinates():
    m = VoxelVoteMap(0.1, 6, initial_capacity=4)
    rng = np.random.default_rng(1)
    pts = rng.uniform(-50, 50, size=(5000, 3))
    m.integrate(pts, rng.integers(0, 6, 5000), np.ones(5000, bool))
    m.integrate(pts, rng.integers(0, 6, 5000), np.ones(5000, bool))   # mismos vóxeles otra vez
    assert len(m) == len(np.unique(np.floor(pts / 0.1), axis=0))
    assert m.total_votes().sum() == 10000
    assert np.allclose(np.sort(m.centroids(), axis=0), np.sort(pts, axis=0))


def test_save_writes_ply_npz_and_stats(tmp_path):
    m = VoxelVoteMap(0.1, 6)
    m.integrate(np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.array([1, 2]), np.ones(2, bool))
    colors = np.array([[128] * 3, [230, 80, 60], [60, 180, 75], [0] * 3, [0] * 3, [0] * 3])
    stats = m.save(str(tmp_path / 'mapa.ply'), colors, extra_stats={'pairs_processed': 7})
    assert stats['voxels_total'] == 2 and stats['pairs_processed'] == 7
    assert stats['voxels_per_class'][1] == 1 and stats['voxels_per_class'][2] == 1
    assert (tmp_path / 'mapa.npz').exists() and (tmp_path / 'mapa_stats.json').exists()

    raw = (tmp_path / 'mapa.ply').read_bytes()
    header, body = raw.split(b'end_header\n')
    assert b'element vertex 2' in header
    assert len(body) == 2 * (3 * 4 + 4 + 4)
    x, y, z, r, g, b, label, votes = struct.unpack('<fffBBBBI', body[:20])
    assert (r, g, b) in [(230, 80, 60), (60, 180, 75)]
    assert votes == 1


def test_write_ply_empty(tmp_path):
    write_ply(str(tmp_path / 'vacio.ply'), np.zeros((0, 3)), np.zeros(0, np.uint8),
              np.zeros(0), np.zeros((6, 3)))
    assert b'element vertex 0' in (tmp_path / 'vacio.ply').read_bytes()
