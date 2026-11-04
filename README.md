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

## Requisitos

- Contenedor Docker de la asignatura (ROS 2 Jazzy, rko_lio).
- GPU NVIDIA recomendada para la segmentación.

## Instalación

Desde Ubuntu (fuera del contenedor), dentro del espacio de trabajo compartido:

```bash
cd ~/ros2_ws/src
git clone https://github.com/dgsolera-ai/oxford-semantic-mapping.git
```

Dentro del contenedor:

```bash
cd ~/ros2_ws/src/oxford-semantic-mapping
./scripts/download_data.sh
```

## Ejecución (un único comando)

```bash
./scripts/run.sh data/bag/<secuencia>
```

En otra terminal, RViz con el tópico `/semantic_map`.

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
