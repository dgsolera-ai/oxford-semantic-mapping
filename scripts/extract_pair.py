#!/usr/bin/env python3
"""
Saca de la rosbag de Oxford Spires una imagen de la camara 0 y la nube del
LiDAR mas cercana en el tiempo, para probar la proyeccion camara-LiDAR.

Uso (dentro del contenedor):
  python3 scripts/extract_pair.py <ruta_bag> [segundo] [carpeta_salida]

  python3 scripts/extract_pair.py ~/ros2_ws/1710255615_2024-03-12-15-00-16 30 data/pair

Guarda en la carpeta de salida:
  image.png   la foto
  cloud.npy   array (N, 3) con x, y, z de cada punto, en el frame de la nube
  info.txt    tiempos, diferencia entre foto y nube, frames y tamanos
"""
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, PointCloud2
from sensor_msgs_py import point_cloud2

IMAGE_TOPIC = '/alphasense_driver_ros/cam0/debayered/image/compressed'
LIDAR_TOPIC = '/hesai/pandar'


def stamp_sec(msg):
    """Hora del sensor (cabecera del mensaje) en segundos."""
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bag = os.path.expanduser(sys.argv[1])
    offset = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    out_dir = sys.argv[3] if len(sys.argv) > 3 else 'data/pair'
    os.makedirs(out_dir, exist_ok=True)

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[IMAGE_TOPIC, LIDAR_TOPIC]))

    t_start = None
    image_msg = None
    lidar_before = None
    lidar_after = None

    while reader.has_next():
        topic, data, t_bag = reader.read_next()
        t_bag *= 1e-9
        if t_start is None:
            t_start = t_bag

        if topic == LIDAR_TOPIC:
            msg = deserialize_message(data, PointCloud2)
            if image_msg is None:
                lidar_before = msg          # la ultima nube antes de la foto
            else:
                lidar_after = msg           # la primera nube despues de la foto
                break
        elif image_msg is None and t_bag - t_start >= offset:
            image_msg = deserialize_message(data, CompressedImage)

    if image_msg is None:
        print(f'La bag dura menos de {offset} s. Prueba con un segundo menor.')
        sys.exit(1)

    # Nos quedamos con la nube cuya hora este mas cerca de la de la foto
    t_img = stamp_sec(image_msg)
    candidates = [m for m in (lidar_before, lidar_after) if m is not None]
    cloud_msg = min(candidates, key=lambda m: abs(stamp_sec(m) - t_img))
    dt_ms = (stamp_sec(cloud_msg) - t_img) * 1000

    # Foto: viene comprimida, la descomprimimos
    image = cv2.imdecode(np.frombuffer(image_msg.data, np.uint8), cv2.IMREAD_COLOR)
    cv2.imwrite(os.path.join(out_dir, 'image.png'), image)

    # Nube: nos quedamos con x, y, z de cada punto (sin los NaN)
    pts = point_cloud2.read_points(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
    xyz = np.column_stack([pts['x'], pts['y'], pts['z']]).astype(np.float64)
    np.save(os.path.join(out_dir, 'cloud.npy'), xyz)

    info = [
        f'bag: {bag}',
        f'segundo pedido: {offset}',
        f'imagen: topic {IMAGE_TOPIC}, frame "{image_msg.header.frame_id}", '
        f'hora {t_img:.3f}, tamano {image.shape[1]}x{image.shape[0]}',
        f'nube:   topic {LIDAR_TOPIC}, frame "{cloud_msg.header.frame_id}", '
        f'hora {stamp_sec(cloud_msg):.3f}, {len(xyz)} puntos',
        f'diferencia nube - imagen: {dt_ms:+.1f} ms',
        f'campos de la nube: {[f.name for f in cloud_msg.fields]}',
    ]
    with open(os.path.join(out_dir, 'info.txt'), 'w') as f:
        f.write('\n'.join(info) + '\n')
    print('\n'.join(info))
    print(f'\nGuardado en {out_dir}/: image.png, cloud.npy, info.txt')


if __name__ == '__main__':
    main()
