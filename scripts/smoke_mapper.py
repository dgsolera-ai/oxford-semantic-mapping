#!/usr/bin/env python3
"""Prueba real por ROS del nodo de la Parte 3, sin bag, sin rko_lio y sin GPU.

Se ejecuta dentro del contenedor, después de compilar (source install/setup.bash):
  python3 scripts/smoke_mapper.py [carpeta_calibracion]

Crea el semantic_mapper_node de verdad y otro nodo que hace de rko_lio + segmentación:
  - TF odom -> base: la base en (100, 50, 0) del mapa.
  - Nube en el frame base (como /rko_lio/deskewed_scan):
      una pared 10 m por delante (x = 10) y otra 10 m por detrás (x = -10).
  - Imagen de clases 1440x1080 (como /semantic/labels) partida en cuadrantes:
      arriba-izquierda = 1 (edificio), arriba-derecha = 2 (vegetación), abajo = 3 (suelo).

Comprueba por el middleware:
  - El extrínseco base -> LiDAR: sin TF, se usa T_base_lidar de sensor.yaml.
  - La cadena base -> pandar -> cam0 de la Parte 2: la cámara mira hacia delante, sin
    espejo ni giro. Arriba-izquierda de la pared = 1, arriba-derecha = 2, abajo = 3.
  - Que la pared de detrás no recibe votos.
  - Que /semantic_map llega con las coordenadas en odom (x ~ 110 delante, ~ 90 detrás).
  - Que el servicio ~/save_map escribe el PLY, el NPZ y el JSON.
"""
import os
import sys
import tempfile
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from semantic_mapping.semantic_mapper_node import SemanticMapperNode

BASE_IN_ODOM = (100.0, 50.0, 0.0)


def wall(x):
    y, z = np.meshgrid(np.arange(-4, 4.01, 0.05), np.arange(-1.5, 2.51, 0.05))
    return np.column_stack([np.full(y.size, x), y.ravel(), z.ravel()]).astype(np.float32)


def make_xyz_cloud(points, stamp):
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = 'base', stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.point_step, msg.row_step = 12, 12 * len(points)
    msg.is_dense, msg.data = True, points.tobytes()
    return msg


def make_labels(stamp):
    labels = np.full((1080, 1440), 3, np.uint8)
    labels[:540, :720] = 1
    labels[:540, 720:] = 2
    msg = Image()
    msg.header.frame_id, msg.header.stamp = 'cam0_sensor_frame', stamp
    msg.height, msg.width, msg.encoding, msg.step = 1080, 1440, 'mono8', 1440
    msg.data = labels.tobytes()
    return msg


def main():
    calib_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'data/calibration')
    out_dir = tempfile.mkdtemp(prefix='smoke_mapper_')
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=false',
                     '-p', f'calibration_dir:={calib_dir}',
                     '-p', f'save_path:={out_dir}/mapa.ply',
                     '-p', 'publish_period:=0.5', '-p', 'save_on_shutdown:=false'])
    mapper = SemanticMapperNode()
    probe = Node('smoke_mapper_probe')
    tf_pub = TransformBroadcaster(probe)
    cloud_pub = probe.create_publisher(PointCloud2, '/rko_lio/deskewed_scan', 10)
    labels_pub = probe.create_publisher(Image, '/semantic/labels', 10)
    maps = []
    probe.create_subscription(PointCloud2, '/semantic_map', maps.append, 1)
    save = probe.create_client(Trigger, '/semantic_mapper_node/save_map')
    executor = SingleThreadedExecutor()
    executor.add_node(mapper)
    executor.add_node(probe)

    def spin_for(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.05)

    try:
        deadline = time.monotonic() + 20
        while (cloud_pub.get_subscription_count() < 1 or labels_pub.get_subscription_count() < 1) \
                and time.monotonic() < deadline:
            spin_for(0.1)
        assert cloud_pub.get_subscription_count() >= 1, 'El mapper no se suscribe a la nube'

        points = np.vstack([wall(10.0), wall(-10.0)])
        for _ in range(5):
            stamp = probe.get_clock().now().to_msg()
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id, tf.header.stamp = 'odom', 'base', stamp
            tf.transform.translation.x = BASE_IN_ODOM[0]
            tf.transform.translation.y = BASE_IN_ODOM[1]
            tf.transform.translation.z = BASE_IN_ODOM[2]
            tf.transform.rotation.w = 1.0
            tf_pub.sendTransform(tf)
            spin_for(0.2)                     # que la TF llegue antes que la nube
            cloud_pub.publish(make_xyz_cloud(points, stamp))
            labels_pub.publish(make_labels(stamp))
            spin_for(0.5)                     # la primera vez espera 1 s a la TF base->pandar

        assert mapper.stats['pairs'] >= 3, f'Solo se procesaron {mapper.stats["pairs"]} parejas'
        maps.clear()
        spin_for(2.0)
        assert maps, 'No llega /semantic_map'
        m = point_cloud2.read_points(maps[-1], field_names=('x', 'y', 'z', 'label'))
        x, y, z, label = (np.asarray(m[k], np.float64) for k in ('x', 'y', 'z', 'label'))
        assert maps[-1].header.frame_id == 'odom'
        front, back = np.abs(x - 110) < 0.2, np.abs(x - 90) < 0.2
        assert front.sum() > 1000 and back.sum() > 1000, 'Las paredes no están donde deben en odom'
        y_base, z_base = y - BASE_IN_ODOM[1], z

        def share(mask, cls):
            return float(np.mean(label[mask] == cls))
        checks = {
            'arriba-izquierda = edificio (1)': share(front & (z_base > 1) & (y_base > 1), 1),
            'arriba-derecha = vegetacion (2)': share(front & (z_base > 1) & (y_base < -1), 2),
            'abajo = suelo (3)': share(front & (z_base < -0.8), 3),
            'pared de detras sin clase (0)': share(back, 0),
        }
        for name, value in checks.items():
            print(f'  {name:34s} {value:6.1%}')
        assert all(v > 0.95 for v in checks.values()), 'Etiquetas incoherentes (ver tabla)'

        assert save.wait_for_service(timeout_sec=5)
        future = save.call_async(Trigger.Request())
        executor.spin_until_future_complete(future, timeout_sec=30)
        assert future.result() is not None and future.result().success, future.result()
        for suffix in ('.ply', '.npz', '_stats.json'):
            assert os.path.isfile(f'{out_dir}/mapa{suffix}'), suffix
        print(f'PASS: TF + nube + etiquetas -> semantic_mapper_node -> /semantic_map y save_map '
              f'({mapper.stats["pairs"]} parejas, ficheros en {out_dir})')
    finally:
        executor.shutdown()
        probe.destroy_node()
        mapper.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
