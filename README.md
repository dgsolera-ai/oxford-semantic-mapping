# Oxford Semantic Mapping

![Construcción del mapa semántico en tiempo real](docs/figuras/demo_mapa.gif)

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
│   ├── semantic_mapper_node.py   Parte 3 · integración y mapa 3D (nodo)
│   ├── geometry.py               Parte 3 · transformaciones y etiquetado de una nube
│   └── voxel_map.py              Parte 3 · mapa de vóxeles con votación
├── launch/semantic_map.launch.py segmentación + mapa + RViz
├── config/                  clases, colores, parámetros y vista de RViz
└── test/
scripts/                     descarga de datos, ejecución con un comando y evaluación (Parte 4)
docs/                        documentación de cada parte, resultados y figuras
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

Dentro del contenedor, después de `bash scripts/setup_segmentation.sh cuda` (modelo) y
con el `oxford_spires.yaml` de rko_lio de la Práctica I en `~/ros2_ws/`:

```bash
./scripts/run.sh ~/ros2_ws/1710255615_2024-03-12-15-00-16          # [RATE=0.5] [cuda|cpu]
```

Lanza rko_lio, la segmentación, el mapa semántico y RViz (vista ya configurada con
`/semantic_map`), reproduce la bag y guarda el mapa en `outputs/<fecha>/semantic_map.ply`
(+ `.npz` y `_stats.json`). Detalles en [docs/parte3.md](docs/parte3.md).

`run.sh` activa también `scripts/fastdds_grande.xml` (`FASTRTPS_DEFAULT_PROFILES_FILE`):
sin ese perfil, Fast DDS perdía ~85 % de las nubes del LiDAR por su tamaño (> 1 MB).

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

## Parte 3 · Integración en ROS 2 y mapa 3D

`semantic_mapper_node` empareja cada nube corregida de rko_lio (`/rko_lio/frame`, frame
`pandar`) con la imagen de `/semantic/labels` de hora más cercana (< 25 ms). Pasa los puntos
al LiDAR en el instante de la foto (compensa el movimiento entre las dos medidas con TF) y
los etiqueta con la Parte 2.
Después acumula los votos de clase en un mapa de vóxeles de 10 cm en `odom`.

| Interfaz | Tipo |
| --- | --- |
| `/semantic_map` (salida, *transient local*) | `sensor_msgs/PointCloud2` x y z rgb label |
| `/semantic/labeled_scan` (salida) | `sensor_msgs/PointCloud2`, última nube etiquetada |
| `/semantic_mapper_node/save_map` | `std_srvs/Trigger` → PLY + NPZ + JSON |

- [Arquitectura, algoritmo, ejecución y parámetros](docs/parte3.md).
- Pruebas: `python3 -m pytest semantic_mapping/test/test_mapping.py -v` (14 tests, sin ROS).
- Prueba por ROS sin bag ni GPU: `python3 scripts/smoke_mapper.py data/calibration`.
- Resultado con la bag completa (Keble College 02): 3005 de 3007 nubes procesadas, 29 ms por
  nube de media, 3,2 M vóxeles (2,07 M con clase).

### Demo visual (vídeo)

Para ver a la vez la cámara, la segmentación en colores y el mapa, como en el GIF de arriba.
Cada comando en su terminal del contenedor:

```bash
python3 scripts/demo_colores.py                                     # 1) colores de la segmentación
RVIZ=false ./scripts/run.sh ~/ros2_ws/1710255615_2024-03-12-15-00-16  # 2) el sistema, sin su RViz
rviz2 -d scripts/demo.rviz                                          # 3) RViz con cámara, segmentación y mapa
```

`demo_colores.py` no forma parte del sistema: solo publica `/demo/camara` y
`/demo/segmentacion` para mostrarlas en RViz.

## Parte 4 · Evaluación

Segmentación frente a 12 fotos etiquetadas a mano: **mIoU 0,577** (suelo 0,81, edificio 0,76,
vegetación 0,37) y análisis del mapa (reparto de clases, confianza, votos, `min_votes`,
inclinación del suelo).

- [Protocolo, tablas y figuras](docs/parte4.md).
- `python3 scripts/evaluate_segmentation.py --pred <predicciones> --ref <referencia> --output <carpeta>`
- `python3 scripts/analyze_map.py --run-dir outputs/<fecha> --output outputs/eval --figures docs/figuras`
- Pruebas: `python3 -m pytest scripts/test_parte4.py -v`.

## Equipo

| Parte | Responsable |
| --- | --- |
| 1 · Segmentación de imágenes | Carlos Pérez Amat |
| 2 · Proyección cámara-LiDAR | Dennis García Solera |
| 3 · Integración en ROS 2 y mapa 3D | Joel Expósito Bajo |
| 4 · Evaluación y resultados | Paulino Sanchiz Martinez |

## Forma de trabajo

- Cada uno trabaja en su rama (`parte1-segmentacion`, `parte2-proyeccion`, `parte3-integracion`, `parte4-evaluacion`) y la une a `main` cuando funciona.
- `main` siempre tiene que funcionar.
- Nunca se suben rosbags, imágenes extraídas ni pesos de modelos (ver `.gitignore`).
