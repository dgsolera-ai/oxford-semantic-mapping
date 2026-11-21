"""PARTE 3 · Integración en ROS 2 y mapa 3D (Joel).

Sincroniza la nube corregida de rko_lio con la imagen de clases (Parte 1),
etiqueta cada punto con projection.py (Parte 2), lo coloca en el mapa con
la pose de rko_lio y decide la clase final por votación entre vistas.

Interfaz acordada:
  entradas: /rko_lio/frame (PointCloud2), /semantic/labels (Image mono8), TF odom -> pandar
  salida:   /semantic_map  sensor_msgs/PointCloud2 con color (rgb) y clase (label)
"""
import rclpy
from rclpy.node import Node


class SemanticMapperNode(Node):

    def __init__(self):
        super().__init__('semantic_mapper_node')
        self.declare_parameter('cloud_topic', '/rko_lio/frame')
        self.declare_parameter('labels_topic', '/semantic/labels')
        self.declare_parameter('map_frame', 'odom')
        self.declare_parameter('voxel_size', 0.10)
        self.declare_parameter('calibration_dir', 'data/calibration')
        self.declare_parameter('camera', 'cam0')
        # TODO (Parte 3): sincronizar nube + etiquetas (message_filters),
        # etiquetar con projection.labels_for_points, transformar con TF,
        # acumular con votación por vóxel y publicar /semantic_map.
        self.get_logger().info('semantic_mapper_node listo (esqueleto)')


def main():
    rclpy.init()
    node = SemanticMapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
