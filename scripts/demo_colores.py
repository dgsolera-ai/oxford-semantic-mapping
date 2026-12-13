#!/usr/bin/env python3
"""
Demo para el vídeo: muestra la segmentación en colores encima de la foto de cam0.

Escucha la foto comprimida de cam0 y la imagen de clases de /semantic/labels. Las dos
llevan la misma hora, porque la segmentación copia la cabecera de la foto. Publica:
  /demo/camara        la foto (rgb8, a mitad de tamaño)
  /demo/segmentacion  la misma foto mezclada con el color de la clase de cada píxel

No forma parte del sistema: solo sirve para verlo en RViz (scripts/demo.rviz).

Uso (dentro del contenedor, en su propia terminal, antes de lanzar run.sh):
  python3 scripts/demo_colores.py
"""
import os

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM_TOPIC = '/alphasense_driver_ros/cam0/debayered/image/compressed'
ESCALA = 0.5           # las fotos se publican a 720x540 para que RViz vaya fluido
MEZCLA = 0.55          # peso de los colores sobre la foto (0 = solo foto, 1 = solo colores)
BALANCE_BLANCOS = True # las fotos del dataset salen verdosas; esto lo corrige un poco


def tabla_colores():
    """Tabla de 256 colores: la fila i es el color RGB de la clase i (classes.yaml)."""
    with open(os.path.join(REPO, 'semantic_mapping', 'config', 'classes.yaml')) as f:
        clases = yaml.safe_load(f)['classes']
    lut = np.zeros((256, 3), np.uint8)
    for c in clases:
        lut[c['id']] = c['color']
    return lut


def balance_blancos(rgb):
    """'Mundo gris': escala cada canal para que los tres tengan la misma media."""
    medias = rgb.reshape(-1, 3).mean(axis=0)
    factores = medias.mean() / np.maximum(medias, 1)
    return np.clip(rgb * factores, 0, 255).astype(np.uint8)


def a_mensaje(rgb, header):
    msg = Image()
    msg.header = header
    msg.height, msg.width = rgb.shape[:2]
    msg.encoding = 'rgb8'
    msg.step = msg.width * 3
    msg.data = rgb.tobytes()
    return msg


class Demo(Node):
    def __init__(self):
        super().__init__('demo_colores')
        self.lut = tabla_colores()
        self.fotos = {}   # hora de la foto -> foto RGB reducida (las últimas 40)
        self.create_subscription(CompressedImage, CAM_TOPIC, self.on_foto, qos_profile_sensor_data)
        self.create_subscription(Image, '/semantic/labels', self.on_clases, 10)
        self.pub_cam = self.create_publisher(Image, '/demo/camara', 5)
        self.pub_seg = self.create_publisher(Image, '/demo/segmentacion', 5)
        self.get_logger().info('demo_colores listo: /demo/camara y /demo/segmentacion')

    def on_foto(self, msg):
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        bgr = cv2.resize(bgr, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if BALANCE_BLANCOS:
            rgb = balance_blancos(rgb)
        hora = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self.fotos[hora] = rgb
        while len(self.fotos) > 40:                 # olvidar las más antiguas
            del self.fotos[next(iter(self.fotos))]
        self.pub_cam.publish(a_mensaje(rgb, msg.header))

    def on_clases(self, msg):
        foto = self.fotos.get((msg.header.stamp.sec, msg.header.stamp.nanosec))
        if foto is None:                            # su foto ya no está guardada
            return
        clases = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        clases = cv2.resize(clases, (foto.shape[1], foto.shape[0]), interpolation=cv2.INTER_NEAREST)
        colores = self.lut[clases]                  # cada número de clase -> su color
        mezcla = cv2.addWeighted(foto, 1 - MEZCLA, colores, MEZCLA, 0)
        self.pub_seg.publish(a_mensaje(mezcla, msg.header))


def main():
    rclpy.init()
    nodo = Demo()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
