"""PARTE 1 · Segmentación de imágenes (Carlos).

Recibe las imágenes de la cámara y publica la "imagen de clases":
misma resolución que la imagen original, un píxel = número de clase (mono8).

Interfaz acordada:
  entrada:  sensor_msgs/CompressedImage  (tópicos en params.yaml)
  salida:   /semantic/labels  sensor_msgs/Image (mono8), mismo header que la imagen
"""
import rclpy
from rclpy.node import Node


class SegmentationNode(Node):

    def __init__(self):
        super().__init__('segmentation_node')
        self.declare_parameter('image_topics', [''])
        self.declare_parameter('model', '')
        self.declare_parameter('device', 'cuda')
        # TODO (Parte 1): cargar el modelo, suscribirse a las imágenes,
        # segmentar y publicar la imagen de clases en /semantic/labels.
        self.get_logger().info('segmentation_node listo (esqueleto)')


def main():
    rclpy.init()
    node = SegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
