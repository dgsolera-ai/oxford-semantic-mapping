"""PARTE 1 · Segmentación de imágenes (Carlos).

Recibe las imágenes de la cámara y publica la "imagen de clases":
misma resolución que la imagen original, un píxel = número de clase (mono8).

Interfaz acordada:
  entrada:  sensor_msgs/CompressedImage  (tópicos en params.yaml)
  salida:   /semantic/labels  sensor_msgs/Image (mono8), mismo header que la imagen
"""
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
from semantic_mapping.segmentation import DEFAULT_MODEL, Segmenter


class SegmentationNode(Node):

    def __init__(self):
        super().__init__('segmentation_node')
        defaults = {
            'image_topics': ['/alphasense_driver_ros/cam0/debayered/image/compressed'],
            'labels_topic': '/semantic/labels', 'model': DEFAULT_MODEL, 'device': 'cuda',
            'input_width': 768, 'input_height': 576, 'classes_file': '',
            'confidence_threshold': 0.0, 'local_files_only': False, 'revision': '',
            'log_every_n': 30, 'warmup_iterations': 1,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        p = lambda key: self.get_parameter(key).value
        topics = p('image_topics')
        if len(topics) != 1 or not topics[0]:
            raise ValueError('Use one image topic per node to preserve camera/calibration identity')
        self.segmenter = Segmenter(model=p('model'), device=p('device'),
                                   width=p('input_width'), height=p('input_height'),
                                   classes_path=p('classes_file') or None,
                                   confidence_threshold=p('confidence_threshold'),
                                   local_files_only=p('local_files_only'), revision=p('revision') or None)
        if p('warmup_iterations') < 0:
            raise ValueError('warmup_iterations must be nonnegative')
        # Initialize CUDA kernels before announcing readiness/accepting real frames.
        for _ in range(p('warmup_iterations')):
            self.segmenter.segment(np.zeros((p('input_height'), p('input_width'), 3), np.uint8))
        # A depth-one input drops old frames when inference cannot keep up.
        sensor_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                reliability=ReliabilityPolicy.BEST_EFFORT)
        self.publisher = self.create_publisher(Image, p('labels_topic'), 5)
        self.subscription = self.create_subscription(CompressedImage, topics[0], self.on_image, sensor_qos)
        self.processed = 0
        self.log_every = max(1, int(p('log_every_n')))
        self.get_logger().info(f'Segmentation ready: {topics[0]} -> {p("labels_topic")}')

    def on_image(self, message):
        start = time.perf_counter()
        try:
            bgr = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('Compressed image could not be decoded')
            result = self.segmenter.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            labels = result.labels
            output = Image()
            output.header = message.header  # acquisition stamp, NEVER publication time
            output.height, output.width = labels.shape
            output.encoding, output.is_bigendian, output.step = 'mono8', 0, labels.shape[1]
            output.data = labels.tobytes()
            self.publisher.publish(output)
            self.processed += 1
            if self.processed % self.log_every == 0:
                self.get_logger().info(f'frames={self.processed} segment_ms={result.elapsed_ms:.1f} '
                                       f'callback_ms={(time.perf_counter()-start)*1000:.1f}')
        except Exception as exc:
            self.get_logger().error(f'Frame rejected: {type(exc).__name__}: {exc}', throttle_duration_sec=5)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SegmentationNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
