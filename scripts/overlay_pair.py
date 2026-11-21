#!/usr/bin/env python3
"""
Prueba de la Parte 2: pinta los puntos del LiDAR encima de la foto,
coloreados por distancia, y compara nuestra proyeccion con la de OpenCV.

Uso (dentro del repositorio):
  python3 scripts/overlay_pair.py [carpeta_par] [carpeta_calibracion] [camara]

  python3 scripts/overlay_pair.py data/pair data/calibration cam0

Guarda <carpeta_par>/overlay.png
"""
import os
import sys

import cv2
import numpy as np

# Para importar projection.py sin compilar el paquete de ROS
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'semantic_mapping'))
from semantic_mapping.projection import (lidar_to_camera, load_calibration,  # noqa: E402
                                         project_points)

MAX_DIST = 30.0   # metros: a partir de aqui el color ya no cambia


def main():
    pair_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/pair'
    calib_dir = sys.argv[2] if len(sys.argv) > 2 else 'data/calibration'
    cam = sys.argv[3] if len(sys.argv) > 3 else 'cam0'

    image = cv2.imread(os.path.join(pair_dir, 'image.png'))
    points = np.load(os.path.join(pair_dir, 'cloud.npy'))
    calib = load_calibration(calib_dir, cam)

    # 1) Nuestra proyeccion
    uv, valid = project_points(points, calib)
    depth = lidar_to_camera(points, calib)[:, 2]
    n_front = int((depth > 0.1).sum())
    print(f'Puntos en la nube:               {len(points)}')
    print(f'Delante de la camara:            {n_front}')
    print(f'Dentro de la foto (validos):     {int(valid.sum())}')

    # 2) Comprobacion con OpenCV (misma calibracion, su funcion de ojo de pez)
    T = calib['T_cam_lidar']
    rvec, _ = cv2.Rodrigues(T[:3, :3])            # el giro en el formato que pide OpenCV
    tvec = T[:3, 3].reshape(3, 1).copy()           # copia: OpenCV la quiere seguida en memoria
    K = np.array([[calib['fx'], 0, calib['cx']],
                  [0, calib['fy'], calib['cy']],
                  [0, 0, 1]])
    D = calib['k'].reshape(4, 1)
    uv_cv, _ = cv2.fisheye.projectPoints(points[valid].reshape(-1, 1, 3), rvec, tvec, K, D)
    diff = np.linalg.norm(uv[valid] - uv_cv.reshape(-1, 2), axis=1)
    print(f'Diferencia con OpenCV (pixeles): media {diff.mean():.6f}, maxima {diff.max():.6f}')

    # 3) Dibujar: cada punto valido, un circulito de color segun su distancia
    #    (cerca = rojo, lejos = azul, con el mapa de colores JET de OpenCV)
    d = np.clip(depth[valid] / MAX_DIST, 0, 1)
    colors = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)
    overlay = image.copy()
    for (u, v), c in zip(uv[valid].astype(int), colors.reshape(-1, 3)):
        cv2.circle(overlay, (int(u), int(v)), 2, tuple(int(x) for x in c), -1)

    out = os.path.join(pair_dir, 'overlay.png')
    cv2.imwrite(out, overlay)
    print(f'\nGuardado {out}')


if __name__ == '__main__':
    main()
