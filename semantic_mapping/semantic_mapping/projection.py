"""PARTE 2 · Proyección cámara-LiDAR (Dennis).

Librería (no es un nodo): la usa semantic_mapper_node (Parte 3).

Interfaz acordada:
  labels_for_points(points_xyz, label_image, calib) -> labels
    points_xyz:  array (N, 3) en el frame del LiDAR
    label_image: array (H, W) uint8 con el número de clase de cada píxel
    calib:       parámetros de la cámara (fisheye) y transformación LiDAR -> cámara
    labels:      array (N,) uint8; 0 = el punto no cae en la imagen
"""
import numpy as np


def load_calibration(path):
    """Lee la calibración del dataset (intrínsecos fisheye + extrínseco LiDAR->cámara)."""
    # TODO (Parte 2)
    raise NotImplementedError


def project_points(points_xyz, calib):
    """Proyecta puntos 3D del LiDAR a píxeles (u, v) con el modelo fisheye.

    Devuelve (uv, valid): uv (N, 2) en píxeles y valid (N,) booleano
    (delante de la cámara y dentro de la imagen).
    """
    # TODO (Parte 2)
    raise NotImplementedError


def labels_for_points(points_xyz, label_image, calib):
    """Clase de cada punto según el píxel de la imagen de clases donde cae."""
    labels = np.zeros(len(points_xyz), dtype=np.uint8)
    uv, valid = project_points(points_xyz, calib)
    u = uv[valid, 0].astype(int)
    v = uv[valid, 1].astype(int)
    labels[valid] = label_image[v, u]
    return labels
