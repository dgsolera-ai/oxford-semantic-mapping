"""PARTE 3 · Integración en ROS 2 y mapa 3D (Joel Expósito Bajo).

Sincroniza la nube corregida de rko_lio con la imagen de clases (Parte 1),
etiqueta cada punto con projection.py (Parte 2), lo coloca en el mapa con
la pose de rko_lio y decide la clase final por votación entre vistas.

Interfaz:
  entradas:  /rko_lio/frame  sensor_msgs/PointCloud2 (frame `base` de rko_lio)
             /semantic/labels        sensor_msgs/Image mono8 (cabecera de la cámara)
             TF  odom -> base        (lo publica rko_lio)
             TF  base -> pandar      (si no existe se usa T_base_lidar de sensor.yaml)
  salidas:   /semantic_map           sensor_msgs/PointCloud2 (x y z rgb label), frame odom
             /semantic/labeled_scan  sensor_msgs/PointCloud2 de la última nube etiquetada
  servicio:  ~/save_map              std_srvs/Trigger -> PLY + NPZ + JSON en save_path

Para cada pareja (nube, etiquetas):
  1. Nube (frame base, instante t_nube) -> odom con la pose de rko_lio en t_nube.
  2. odom -> LiDAR en el instante de la FOTO (t_img): la cámara y el LiDAR no
     disparan a la vez (20 Hz vs 10 Hz) y el sensor se mueve entre medias.
     TF interpola la pose en t_img, así que compensamos ese movimiento.
  3. projection.project_points -> píxel de cada punto -> clase.
  4. Votos en el mapa de vóxeles (voxel_map.py).
"""
import os
import time

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from semantic_mapping import geometry
from semantic_mapping.projection import load_calibration
from semantic_mapping.voxel_map import VoxelVoteMap

# x y z rgb label: el campo rgb (float32 con los bytes 0x00RRGGBB) es el que entiende RViz
_CLOUD_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                         ('rgb', '<u4'), ('label', '<u4')])
_CLOUD_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name='label', offset=16, datatype=PointField.UINT32, count=1),
]


def load_classes(path):
    """classes.yaml -> (nombres, colores (C, 3) uint8) indexados por ID."""
    with open(path) as f:
        classes = yaml.safe_load(f)['classes']
    n = max(c['id'] for c in classes) + 1
    names = [f'clase_{i}' for i in range(n)]
    colors = np.full((n, 3), 128, np.uint8)
    for c in classes:
        names[c['id']] = c['name']
        colors[c['id']] = c['color']
    return names, colors


def image_to_array(msg):
    """sensor_msgs/Image mono8 -> array (alto, ancho) uint8 (respeta el step)."""
    if msg.encoding not in ('mono8', '8UC1'):
        raise ValueError(f'Se esperaba mono8 y llegó {msg.encoding}')
    data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return data[:, :msg.width]


def cloud_to_xyz(msg):
    """sensor_msgs/PointCloud2 -> array (N, 3) float64, sin NaN."""
    xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
    return np.asarray(xyz, np.float64).reshape(-1, 3)


def stamp_ns(msg):
    """Hora de la cabecera de un mensaje, en nanosegundos (entero)."""
    return Time.from_msg(msg.header.stamp).nanoseconds


def make_cloud(points, labels, colors, frame_id, stamp):
    """(N, 3) + clases -> sensor_msgs/PointCloud2 con x y z rgb label."""
    data = np.empty(len(points), _CLOUD_DTYPE)
    data['x'], data['y'], data['z'] = points[:, 0], points[:, 1], points[:, 2]
    rgb = colors[labels].astype(np.uint32)
    data['rgb'] = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    data['label'] = labels
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = _CLOUD_FIELDS
    msg.is_bigendian = False
    msg.point_step = _CLOUD_DTYPE.itemsize
    msg.row_step = msg.point_step * len(points)
    msg.is_dense = True
    msg.data = data.tobytes()
    return msg


class SemanticMapperNode(Node):

    def __init__(self):
        super().__init__('semantic_mapper_node')
        share = get_package_share_directory('semantic_mapping')
        defaults = {
            'cloud_topic': '/rko_lio/frame',
            'labels_topic': '/semantic/labels',
            'map_topic': '/semantic_map',
            'labeled_scan_topic': '/semantic/labeled_scan',
            'map_frame': 'odom',
            'lidar_frame': 'pandar',
            # T_base_lidar a mano [x, y, z, qx, qy, qz, qw]; todo ceros = no usar (TF o sensor.yaml)
            'base_to_lidar_t_xyz_q_xyzw': [0.0] * 7,
            'voxel_size': 0.10,
            'calibration_dir': 'data/calibration',
            'camera': 'cam0',
            'classes_file': os.path.join(share, 'config', 'classes.yaml'),
            'sync_slop': 0.10,              # s: diferencia máxima nube-imagen
            'sync_queue_size': 30,          # imágenes de clases guardadas para emparejar
            'tf_timeout': 0.20,             # s
            'min_range': 1.5,               # m: quita el propio equipo / operador
            'max_range': 40.0,              # m: lejos la proyección es poco fiable
            'min_votes': 1,
            'publish_unlabeled': True,      # vóxeles sin clase (gris) en /semantic_map
            'publish_period': 2.0,          # s (mapa grande: publicar cuesta)
            'save_path': 'outputs/semantic_map.ply',
            'save_on_shutdown': True,
            'log_every_n': 20,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = self._param = lambda key: self.get_parameter(key).value

        calib_dir = os.path.abspath(p('calibration_dir'))
        if not os.path.isfile(os.path.join(calib_dir, 'sensor.yaml')):
            raise FileNotFoundError(f'No hay calibración en {calib_dir}: '
                                    'ejecuta ./scripts/download_data.sh')
        self.calib_dir = calib_dir
        self.calib = load_calibration(calib_dir, p('camera'))
        self.class_names, self.colors = load_classes(p('classes_file'))
        self.map = VoxelVoteMap(p('voxel_size'), len(self.class_names))

        self.tf_buffer = Buffer(cache_time=Duration(seconds=30.0))
        # Hilo propio: así podemos esperar a una TF dentro del callback
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self._cloud_to_lidar = {}       # frame de la nube -> T_lidar_cloud (caché)

        cloud_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                               reliability=ReliabilityPolicy.BEST_EFFORT)
        labels_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                                reliability=ReliabilityPolicy.RELIABLE)
        # Emparejamiento propio: a cada nube le damos la imagen de clases con la hora más
        # cercana (ver _match). Sustituye a ApproximateTimeSynchronizer, que emparejaba en
        # cuanto llegaba un mensaje y, como la segmentación tarda más que rko_lio, cogía
        # una imagen anterior a la buena (50-90 ms de diferencia en vez de < 25 ms).
        self._labels = []               # [(hora_ns, imagen de clases)], en orden de hora
        self._pending_clouds = []       # nubes que esperan a que llegue su imagen
        self.cloud_sub = self.create_subscription(PointCloud2, p('cloud_topic'),
                                                  self.on_cloud, cloud_qos)
        self.labels_sub = self.create_subscription(Image, p('labels_topic'),
                                                   self.on_labels, labels_qos)

        # El mapa se publica "latched": RViz lo recibe aunque se abra más tarde
        map_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(PointCloud2, p('map_topic'), map_qos)
        self.scan_pub = self.create_publisher(PointCloud2, p('labeled_scan_topic'), 5)
        self.timer = self.create_timer(p('publish_period'), self.publish_map)
        self.save_srv = self.create_service(Trigger, '~/save_map', self.on_save)

        self.stats = {'clouds_in': 0, 'pairs': 0, 'skipped_no_tf': 0,
                      'no_motion_compensation': 0, 'no_label': 0,
                      'points_in': 0, 'points_observed': 0, 'time_ms': []}
        self._map_changed = False          # True cuando entra una nube nueva y aun no se ha publicado
        self._last_stamp = None
        self.get_logger().info(
            f'semantic_mapper_node listo: {p("cloud_topic")} + {p("labels_topic")} '
            f'-> {p("map_topic")} (frame {p("map_frame")}, vóxel {p("voxel_size")} m, '
            f'cámara {p("camera")})')

    # ------------------------------------------------------------------ TF
    def _lookup(self, target, source, stamp, timeout=None):
        tf = self.tf_buffer.lookup_transform(
            target, source, Time.from_msg(stamp),
            timeout=Duration(seconds=self._param('tf_timeout') if timeout is None else timeout))
        return geometry.transform_msg_to_matrix(tf.transform)

    def _lidar_from_cloud(self, cloud_frame, stamp):
        """T_lidar_cloud: de la nube de rko_lio (frame base) al frame del LiDAR."""
        if cloud_frame in self._cloud_to_lidar:
            return self._cloud_to_lidar[cloud_frame]
        lidar_frame = self._param('lidar_frame')
        manual = [float(v) for v in self._param('base_to_lidar_t_xyz_q_xyzw')]
        if len(manual) == 7 and any(manual[3:]):
            T = geometry.invert(geometry.make_transform(manual[:3], manual[3:]))
            source = f'parámetro base_to_lidar_t_xyz_q_xyzw {manual}'
        elif cloud_frame == lidar_frame:
            T, source = np.eye(4), 'identidad'
        else:
            try:
                T = self._lookup(lidar_frame, cloud_frame, stamp, timeout=1.0)
                source = 'TF'
            except TransformException:
                T = geometry.invert(geometry.load_base_to_lidar(self.calib_dir))
                source = 'sensor.yaml (T_base_lidar)'
        self.get_logger().info(f'Extrínseco {cloud_frame} -> {lidar_frame}: {source}')
        self._cloud_to_lidar[cloud_frame] = T
        return T

    # ------------------------------------------------------- emparejamiento
    def on_labels(self, msg):
        self._labels.append((stamp_ns(msg), msg))
        del self._labels[:-self._param('sync_queue_size')]   # solo las más recientes
        self._match()

    def on_cloud(self, msg):
        self.stats['clouds_in'] += 1
        self._pending_clouds.append(msg)
        self._match()

    def _match(self):
        """Empareja cada nube pendiente con la imagen de clases de hora más cercana.

        Las imágenes llegan en orden de hora. Mientras no haya llegado ninguna imagen
        posterior a la nube, la más cercana puede estar todavía en camino (la
        segmentación tarda), así que la nube espera.
        """
        slop_ns = int(self._param('sync_slop') * 1e9)
        while self._pending_clouds and self._labels:
            cloud = self._pending_clouds[0]
            t_cloud = stamp_ns(cloud)
            if self._labels[-1][0] < t_cloud:
                break                              # su imagen aún no ha llegado: esperar
            self._pending_clouds.pop(0)
            t_label, labels = min(self._labels, key=lambda item: abs(item[0] - t_cloud))
            if abs(t_label - t_cloud) <= slop_ns:
                self.on_pair(cloud, labels)
            else:
                self.stats['no_label'] += 1        # ninguna imagen lo bastante cerca
        # Si la segmentación se para, no acumular nubes sin fin
        del self._pending_clouds[:-self._param('sync_queue_size')]

    # ------------------------------------------------------------ callback
    def on_pair(self, cloud_msg, labels_msg):
        start = time.perf_counter()
        p = self._param
        map_frame, cloud_frame = p('map_frame'), cloud_msg.header.frame_id
        try:
            label_image = image_to_array(labels_msg)
            if label_image.shape != (self.calib['height'], self.calib['width']):
                raise ValueError(f'Imagen de clases {label_image.shape} distinta de la '
                                 f'calibración ({self.calib["height"]}, {self.calib["width"]})')
            points = cloud_to_xyz(cloud_msg)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return

        rng = np.linalg.norm(points, axis=1)
        points = points[(rng >= p('min_range')) & (rng <= p('max_range'))]
        if len(points) == 0:
            return

        # 1. Pose de la nube en el mapa (instante de la nube)
        try:
            T_map_cloud = self._lookup(map_frame, cloud_frame, cloud_msg.header.stamp)
        except TransformException as exc:
            self.stats['skipped_no_tf'] += 1
            self.get_logger().warn(f'Sin TF {map_frame} <- {cloud_frame}: {exc}',
                                   throttle_duration_sec=5.0)
            return
        # 2. Pose del sensor en el instante de la foto (compensación de movimiento).
        #    Sin esperar (timeout 0): si rko_lio aún no la ha publicado, la foto está a
        #    menos de ~25 ms de la nube y vale la pose de la nube.
        try:
            T_map_cloud_img = self._lookup(map_frame, cloud_frame, labels_msg.header.stamp,
                                           timeout=0.0)
        except TransformException:
            T_map_cloud_img = T_map_cloud
            self.stats['no_motion_compensation'] += 1

        # 3. Clase de cada punto (Parte 2), en el instante de la foto
        T_lidar_cloud = self._lidar_from_cloud(cloud_frame, cloud_msg.header.stamp)
        points_map, labels, observed = geometry.label_cloud(
            points, T_map_cloud, T_map_cloud_img, T_lidar_cloud, label_image, self.calib)

        # 4. Votación en el mapa
        self.map.integrate(points_map, labels, observed)
        self._map_changed = True

        self.scan_pub.publish(make_cloud(points_map[observed], labels[observed], self.colors,
                                         map_frame, cloud_msg.header.stamp))
        self._last_stamp = cloud_msg.header.stamp
        elapsed = (time.perf_counter() - start) * 1000
        s = self.stats
        s['pairs'] += 1
        s['points_in'] += len(points)
        s['points_observed'] += int(observed.sum())
        s['time_ms'].append(elapsed)
        if s['pairs'] % max(1, p('log_every_n')) == 0:
            dt = abs((Time.from_msg(cloud_msg.header.stamp)
                      - Time.from_msg(labels_msg.header.stamp)).nanoseconds) * 1e-6
            self.get_logger().info(
                f'nubes={s["clouds_in"]} parejas={s["pairs"]} vóxeles={len(self.map)} '
                f'puntos_en_foto={observed.mean():.0%} dt_nube_img={dt:.0f}ms '
                f'proceso={elapsed:.0f}ms (media {np.mean(s["time_ms"]):.0f}ms) '
                f'sin_tf={s["skipped_no_tf"]} sin_compensar={s["no_motion_compensation"]} '
                f'sin_imagen={s["no_label"]}')

    # ---------------------------------------------------------- publicación
    def publish_map(self):
        if len(self.map) == 0 or not self._map_changed:
            return
        points, labels, _ = self.map.select(self._param('min_votes'),
                                            self._param('publish_unlabeled'))
        stamp = self._last_stamp or self.get_clock().now().to_msg()
        self.map_pub.publish(make_cloud(points, labels, self.colors,
                                        self._param('map_frame'), stamp))
        self._map_changed = False

    def save(self):
        # Con tiempo simulado el timer se para al acabar la bag: publicamos el mapa final aquí
        self.publish_map()
        path = os.path.abspath(self._param('save_path'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        times = self.stats['time_ms']
        extra = {
            'class_names': self.class_names,
            'camera': self._param('camera'),
            'clouds_received': self.stats['clouds_in'],
            'pairs_processed': self.stats['pairs'],
            'pairs_skipped_no_tf': self.stats['skipped_no_tf'],
            'pairs_without_motion_compensation': self.stats['no_motion_compensation'],
            'clouds_without_label': self.stats['no_label'],
            'points_in': self.stats['points_in'],
            'points_observed': self.stats['points_observed'],
            'time_ms_mean': float(np.mean(times)) if times else 0.0,
            'time_ms_p95': float(np.percentile(times, 95)) if times else 0.0,
            'parameters': {k: self._param(k) for k in (
                'voxel_size', 'sync_slop', 'min_range', 'max_range', 'min_votes')},
        }
        stats = self.map.save(path, self.colors, self._param('min_votes'),
                              self._param('publish_unlabeled'), extra)
        self.get_logger().info(f'Mapa guardado en {path} ({stats["voxels_saved"]} vóxeles)')
        return path

    def on_save(self, request, response):
        try:
            response.message = self.save()
            response.success = True
        except Exception as exc:  # el servicio informa del fallo en vez de tirar el nodo
            response.success, response.message = False, f'{type(exc).__name__}: {exc}'
        return response


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SemanticMapperNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node._param('save_on_shutdown') and len(node.map):
                try:
                    node.save()
                except Exception as exc:
                    print(f'No se pudo guardar el mapa al cerrar: {exc}')
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
