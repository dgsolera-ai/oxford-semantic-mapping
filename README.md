# Oxford Semantic Mapping

Mapa semántico 3D con **ROS 2 Jazzy** a partir de las imágenes y el LiDAR del
[Oxford Spires Dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/):
cada punto de la nube queda etiquetado según lo que es (edificio, vegetación, suelo, persona…).

Práctica II de **Robótica Inteligente**, Grado en Ingeniería en Inteligencia Artificial,
Universidad de Alicante (curso 2026/27). Opción 4: interpretación y representación semántica del entorno.

## Cómo funciona

```
imágenes ──► [1] segmentación ──► imagen de clases ─┐
                                                    ├─► [2] proyección cámara-LiDAR ─► clase por punto
rosbag ──► rko_lio ──► nube corregida + pose ───────┘                                       │
                                                         [3] mapa 3D (votación) ◄───────────┘
                                                                   │
                                                          /semantic_map ──► RViz
```

## Estructura

```
semantic_mapping/            paquete ROS 2 (ament_python)
├── semantic_mapping/
│   ├── segmentation_node.py      Parte 1 · segmentación de imágenes
│   ├── projection.py             Parte 2 · proyección cámara-LiDAR (librería)
│   └── semantic_mapper_node.py   Parte 3 · integración y mapa 3D
├── launch/semantic_map.launch.py
├── config/                  clases, colores y parámetros
└── test/
scripts/                     descarga de datos y ejecución con un comando
docs/                        figuras y notas para la memoria
```

## Parte 1 · Segmentación (Carlos)

Implementada con SegFormer B0 Cityscapes. Recibe una imagen RGB y devuelve IDs
`uint8` a resolución original; el nodo publica `/semantic/labels` en `mono8`
con la cabecera de captura. Mantiene los IDs y colores de la interfaz inicial.

- [Instalación, uso e interfaz](docs/parte1.md).
- [Resultados medidos y límites](docs/resultados_parte1.md).
- [Validación desde rosbag](docs/validacion_rosbag.md).

Preparación y demo de esta parte dentro del Docker de clase:

```bash
bash scripts/setup_segmentation.sh cuda
bash scripts/run_segmentation.sh /ruta/a/la/rosbag 0.25 cuda
```

El nodo de mapa global y `scripts/run.sh` siguen siendo el esqueleto de la parte 3;
la implementación de la parte 1 no completa por sí sola la demo 3D del grupo.

## Requisitos

- Contenedor Docker de la asignatura (ROS 2 Jazzy, rko_lio).
- GPU NVIDIA recomendada para la segmentación.

## Instalación

Desde Ubuntu (fuera del contenedor), dentro del espacio de trabajo compartido:

```bash
cd ~/ros2_ws/src
git clone https://github.com/dgsolera-ai/oxford-semantic-mapping.git
cd oxford-semantic-mapping
./scripts/download_data.sh
```

`download_data.sh` descarga la calibración del dataset en `data/calibration/`
(`sensor.yaml` y `cam-lidar-imu.yaml`). La carpeta `data/` no se sube al repositorio.

La rosbag es la secuencia de Keble College del 12/03/2024 que ya teníamos de la
Práctica I: `~/ros2_ws/1710255615_2024-03-12-15-00-16`.

## Ejecución (un único comando)

```bash
./scripts/run.sh data/bag/<secuencia>
```

En otra terminal, RViz con el tópico `/semantic_map`.

## Parte 2 · Proyección cámara-LiDAR

`semantic_mapping/semantic_mapping/projection.py` calcula en qué píxel de la foto cae cada
punto del LiDAR (modelo de cámara ojo de pez equidistante, el mismo que `cv2.fisheye`) y,
con la imagen de clases de la Parte 1, la clase de cada punto.

Uso desde Python (por ejemplo, en `semantic_mapper_node.py`):

```python
from semantic_mapping.projection import load_calibration, labels_for_points

calib = load_calibration('data/calibration', 'cam0')     # cam0 = cámara delantera
labels = labels_for_points(points, label_image, calib)
# points:      array (N, 3) con x, y, z en el frame del LiDAR ("pandar")
# label_image: array (1080, 1440) con el número de clase de cada píxel
# labels:      array (N,) con la clase de cada punto; 0 = no cae en la foto
```

Importante: los puntos tienen que estar en el **frame del LiDAR** (`pandar`), como llegan
en `/hesai/pandar`. Si vienen en otro frame (`odom`, `base`...), hay que pasarlos antes a
`pandar`.

Pruebas (dentro del contenedor):

```bash
python3 -m pytest semantic_mapping/test/test_projection.py -v     # 6 tests
python3 scripts/extract_pair.py ~/ros2_ws/1710255615_2024-03-12-15-00-16 30 data/pair
python3 scripts/overlay_pair.py data/pair data/calibration cam0   # genera data/pair/overlay.png
```

## Equipo

| Parte | Responsable |
| --- | --- |
| 1 · Segmentación de imágenes | Carlos Pérez Amat |
| 2 · Proyección cámara-LiDAR | Dennis García Solera |
| 3 · Integración en ROS 2 y mapa 3D | Joel Expósito Bajo |
| 4 · Evaluación, resultados y memoria | Paulino Sanchiz Martinez |

## Forma de trabajo

- Cada uno trabaja en su rama (`parte1-segmentacion`, `parte2-proyeccion`, `parte3-integracion`, `parte4-evaluacion`) y la une a `main` cuando funciona.
- `main` siempre tiene que funcionar.
- Nunca se suben rosbags, imágenes extraídas ni pesos de modelos (ver `.gitignore`).
