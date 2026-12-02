"""PARTE 3 · Utilidades geométricas (Joel Expósito Bajo).

Transformaciones rígidas como matrices homogéneas 4x4. No depende de ROS, así
que se puede probar sin el contenedor.

Convención (la misma que T_cam_lidar en projection.py):
  T_a_b  lleva puntos expresados en el frame b al frame a:  p_a = T_a_b · p_b
"""
import os

import numpy as np
import yaml

from semantic_mapping.projection import project_points


def quat_to_matrix(qx, qy, qz, qw):
    """Matriz de rotación 3x3 a partir de un cuaternio (x, y, z, w). Lo normaliza."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError('Cuaternio nulo')
    x, y, z, w = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def make_transform(translation, quat_xyzw):
    """Matriz 4x4 a partir de una traslación (x, y, z) y un cuaternio (x, y, z, w)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(*quat_xyzw)
    T[:3, 3] = translation
    return T


def transform_msg_to_matrix(transform):
    """geometry_msgs/Transform (o el .transform de un TransformStamped) -> 4x4.

    Solo usa los atributos, así que no hace falta importar los mensajes de ROS.
    """
    t, q = transform.translation, transform.rotation
    return make_transform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))


def invert(T):
    """Inversa de una transformación rígida (más estable que np.linalg.inv)."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def apply(T, points):
    """Aplica T (4x4) a un array (N, 3) de puntos."""
    return points @ T[:3, :3].T + T[:3, 3]


def load_base_to_lidar(calib_dir):
    """T_base_lidar del dataset (sensor.yaml, clave T_base_lidar_t_xyz_q_xyzw).

    rko_lio publica la nube corregida en el frame `base`; la proyección de la
    Parte 2 necesita los puntos en el frame del LiDAR. Si el árbol TF no tiene
    base -> LiDAR, se usa esta calibración.
    """
    with open(os.path.join(calib_dir, 'sensor.yaml')) as f:
        values = yaml.safe_load(f)['sensor']['T_base_lidar_t_xyz_q_xyzw']
    return make_transform(values[:3], values[3:])


def label_cloud(points_cloud, T_map_cloud, T_map_cloud_img, T_lidar_cloud, label_image, calib):
    """Etiqueta una nube con la imagen de clases, compensando el movimiento.

    points_cloud     (N, 3) nube en su frame (base de rko_lio) en el instante t_nube
    T_map_cloud      pose de ese frame en el mapa en t_nube
    T_map_cloud_img  pose del mismo frame en el instante de la foto t_img
    T_lidar_cloud    extrínseco frame de la nube -> LiDAR
    Devuelve (points_map (N, 3), labels (N,) uint8, observed (N,) bool).
    """
    points_map = apply(T_map_cloud, points_cloud)
    # Puntos en el frame del LiDAR tal y como estaba cuando se tomó la foto
    points_lidar = apply(T_lidar_cloud @ invert(T_map_cloud_img), points_map)
    uv, observed = project_points(points_lidar, calib)
    labels = np.zeros(len(points_cloud), np.uint8)
    labels[observed] = label_image[uv[observed, 1].astype(int), uv[observed, 0].astype(int)]
    return points_map, labels, observed
