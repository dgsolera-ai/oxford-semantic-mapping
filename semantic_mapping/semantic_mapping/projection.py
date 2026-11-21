"""PARTE 2 · Proyeccion camara-LiDAR (Dennis Garcia Solera).

Calcula en que pixel de la foto cae cada punto 3D del LiDAR y, con eso,
que clase (edificio, arbol, suelo...) le corresponde a cada punto.

No es un nodo de ROS: es una libreria que usa semantic_mapper_node (Parte 3).

Pasos para cada punto:
  1. Pasarlo del frame del LiDAR al de la camara (matriz T_cam_lidar).
  2. Descartarlo si queda detras de la camara.
  3. Proyectarlo a pixel con el modelo de camara ojo de pez (equidistante).
  4. Descartarlo si cae fuera de la foto.
  5. Leer la clase de ese pixel en la imagen de clases (Parte 1).
"""
import os

import numpy as np
import yaml

MIN_DEPTH = 0.1   # metros: puntos mas cerca que esto delante de la camara se descartan


def load_calibration(calib_dir, cam='cam0'):
    """Lee la calibracion de una camara (cam0 = delantera, cam1 = izquierda, cam2 = derecha).

    - De cam-lidar-imu.yaml saca T_cam_lidar (donde esta la camara respecto al LiDAR).
    - De sensor.yaml saca los intrinsecos (fx, fy, cx, cy), la distorsion (k1..k4)
      y el tamano de la imagen.
    """
    with open(os.path.join(calib_dir, 'cam-lidar-imu.yaml')) as f:
        extrinsics = yaml.safe_load(f)
    T_cam_lidar = np.array(extrinsics[cam]['T_cam_lidar'], dtype=np.float64)

    with open(os.path.join(calib_dir, 'sensor.yaml')) as f:
        cameras = yaml.safe_load(f)['sensor']['cameras']
    # En sensor.yaml las camaras se llaman cam_front/left/right; las buscamos por su topico
    camera = next(c for c in cameras if f'/{cam}/' in c['topic'])
    fx, fy, cx, cy = camera['intrinsics']

    return {
        'T_cam_lidar': T_cam_lidar,
        'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
        'k': np.array(camera['extra_params'], dtype=np.float64),   # k1, k2, k3, k4
        'width': camera['image_width'],
        'height': camera['image_height'],
    }


def lidar_to_camera(points_lidar, calib):
    """Paso 1: mismos puntos, pero medidos desde la camara.

    Un punto p se transforma como  p_cam = R * p + t,
    donde R (giro, 3x3) y t (desplazamiento, 3) salen de la matriz T_cam_lidar (4x4).
    En la camara: X = derecha, Y = abajo, Z = hacia delante (profundidad).
    """
    R = calib['T_cam_lidar'][:3, :3]
    t = calib['T_cam_lidar'][:3, 3]
    return points_lidar @ R.T + t


def fisheye_to_pixel(points_cam, calib):
    """Paso 3: modelo de camara ojo de pez equidistante (Kannala-Brandt, el de OpenCV).

    Solo para puntos con Z > 0 (delante de la camara).
    """
    X, Y, Z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]

    # Coordenadas como en una camara normal (pinhole)
    a = X / Z
    b = Y / Z
    r = np.sqrt(a**2 + b**2)

    # Angulo entre el rayo del punto y el eje de la camara
    theta = np.arctan(r)

    # Ojo de pez: la distancia al centro crece con el angulo (corregido por k1..k4)
    k1, k2, k3, k4 = calib['k']
    theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)

    # Reescalamos (a, b) para que su distancia al centro sea theta_d en vez de r
    # (si el punto esta justo en el eje, r = 0 y no hace falta reescalar)
    scale = np.ones_like(r)
    nonzero = r > 1e-9
    scale[nonzero] = theta_d[nonzero] / r[nonzero]

    # De coordenadas normalizadas a pixeles con la focal y el centro optico
    u = calib['fx'] * a * scale + calib['cx']
    v = calib['fy'] * b * scale + calib['cy']
    return np.column_stack([u, v])


def project_points(points_lidar, calib):
    """Proyecta puntos del LiDAR a la foto.

    Devuelve:
      uv     array (N, 2): columna (u) y fila (v) de cada punto, en pixeles
      valid  array (N,) de True/False: True si el punto esta delante de la camara
             y cae dentro de la foto
    """
    points_cam = lidar_to_camera(points_lidar, calib)

    # Paso 2: solo los que estan delante de la camara
    in_front = points_cam[:, 2] > MIN_DEPTH

    uv = np.full((len(points_lidar), 2), -1.0)
    uv[in_front] = fisheye_to_pixel(points_cam[in_front], calib)

    # Paso 4: solo los que caen dentro de la foto
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < calib['width']) &
              (uv[:, 1] >= 0) & (uv[:, 1] < calib['height']))
    valid = in_front & inside
    return uv, valid


def labels_for_points(points_lidar, label_image, calib):
    """Paso 5: clase de cada punto segun el pixel donde cae.

    label_image: array (alto, ancho) con el numero de clase de cada pixel (Parte 1).
    Devuelve un array (N,) con la clase de cada punto; 0 = no cae en la foto.
    """
    labels = np.zeros(len(points_lidar), dtype=np.uint8)
    uv, valid = project_points(points_lidar, calib)
    u = uv[valid, 0].astype(int)    # columna
    v = uv[valid, 1].astype(int)    # fila
    labels[valid] = label_image[v, u]   # ojo: primero fila (v), luego columna (u)
    return labels
