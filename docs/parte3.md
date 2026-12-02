# Parte 3 · Integración en ROS 2 y mapa 3D

Responsable: Joel Expósito Bajo. Une la segmentación de Carlos (Parte 1), la proyección de
Dennis (Parte 2) y la odometría de rko_lio en un mapa 3D etiquetado. También incluye la
ejecución con un único comando. Lo que se guarda al final sirve de entrada a la evaluación
de Paulino (Parte 4).

## Arquitectura

```
rosbag ──/hesai/pandar, /alphasense_driver_ros/imu──► rko_lio ──/rko_lio/deskewed_scan (frame base)──┐
   │                                                     └──TF odom→base, /rko_lio/odom              │
   │                                                                                                 ▼
   └──/alphasense_driver_ros/cam0/.../compressed──► segmentation_node ──/semantic/labels (mono8)──► semantic_mapper_node
                                                                                                     │
                                         /semantic_map  (PointCloud2 x y z rgb label, frame odom) ◄──┤
                                         /semantic/labeled_scan (última nube etiquetada)        ◄──┤
                                         ~/save_map  (std_srvs/Trigger → PLY + NPZ + JSON)      ◄──┘
```

| Nodo | Paquete | Entradas | Salidas |
|---|---|---|---|
| `rko_lio` | rko_lio (apt) | `/hesai/pandar`, IMU | `/rko_lio/deskewed_scan`, `/rko_lio/odom`, TF `odom→base` |
| `segmentation_node` | semantic_mapping | imagen comprimida de cam0 | `/semantic/labels` |
| `semantic_mapper_node` | semantic_mapping | nube corregida, `/semantic/labels`, TF | `/semantic_map`, `/semantic/labeled_scan`, servicio `~/save_map` |
| `rviz2` | rviz2 | `/semantic_map`, `/semantic/labeled_scan`, `/rko_lio/odom`, TF | — |

Solo se usan interfaces estándar (`sensor_msgs/PointCloud2`, `sensor_msgs/Image`,
`std_srvs/Trigger`, TF2).

### Cambio respecto a la interfaz inicial

El esqueleto esperaba `/rko_lio/frame` y una TF `odom → pandar`. Según la
[documentación de rko_lio](https://prbonn.github.io/rko_lio/pages/ros.html), la nube
corregida se publica en `rko_lio/deskewed_scan`. Solo se publica con
`publish_deskewed_scan:=true` y sus coordenadas están en `base_frame`. La TF que publica
es `odom → base`. Por eso el nodo:

- Se suscribe a `/rko_lio/deskewed_scan`, parámetro `cloud_topic`. `run.sh` lanza rko_lio
  con `publish_deskewed_scan:=true`.
- Pasa los puntos de `base` al LiDAR (`pandar`), que es el frame que espera
  `projection.py`. Usa la TF `base → pandar` si existe. Si no, toma `T_base_lidar` de
  `sensor.yaml`: el LiDAR está 12,4 cm por encima y girado 180° en Z. Si la nube ya
  llega en `pandar`, usa la identidad. El log indica qué opción se ha usado (`Extrínseco
  ... -> pandar: ...`).
- Si el extrínseco de rko_lio es otro, se puede fijar a mano con el parámetro
  `base_to_lidar_t_xyz_q_xyzw` (`[x, y, z, qx, qy, qz, qw]`; con ceros no se usa).

## Qué hace el nodo con cada pareja (nube, imagen de clases)

1. **Sincronización.** `message_filters.ApproximateTimeSynchronizer` empareja la nube y la
   imagen de clases por sus *timestamps* de adquisición. Las etiquetas se publican con la
   cabecera original de la cámara. Parámetros: `sync_slop = 0,1 s`, `sync_queue_size = 30`.
   La cola tolera la latencia de inferencia y las imágenes que descarta la segmentación
   (QoS de profundidad 1).
2. **Filtro de rango.** Se descartan los puntos a menos de 1,5 m, que corresponden al equipo
   y al operador, y los que están a más de 40 m, donde un pequeño error de calibración o de
   pose desplaza mucho el píxel.
3. **Al mapa.** Los puntos se transforman a `odom` con la pose de rko_lio en el instante de la nube.
4. **Compensación de movimiento.** La cámara (20 Hz) y el LiDAR (10 Hz) no disparan a la
   vez, y entre las dos medidas el sensor sigue moviéndose. El nodo vuelve a llevar los
   puntos de `odom` al LiDAR, pero con la pose **en el instante de la foto**; TF interpola
   entre dos poses de rko_lio. Con un desfase de 50 ms y un giro de 30°/s, el error sería
   de 1,5°, unos 18 px en el centro de la imagen. Si TF todavía no tiene esa pose, se usa
   la de la nube y se contabiliza en `sin_compensar`.
5. **Proyección (Parte 2).** `project_points` devuelve el píxel de cada punto y si cae
   dentro de la foto. Los puntos que caen dentro toman la clase del píxel.
6. **Votación por vóxeles** (`voxel_map.py`). Se usan cubos de 10 cm. Cada vóxel acumula
   el centroide de sus puntos y un contador de votos por clase. Solo votan los puntos que
   caen en la foto; los demás aportan geometría. La clase final es la más votada. Una
   persona que cruza o un borde mal segmentado en una vista se corrige con las demás. Los
   votos a clase 0 (cielo, poste, muro...) también cuentan, porque son información del
   modelo.

`geometry.label_cloud` contiene los pasos 3 a 5 y no depende de ROS, de modo que se prueba
sin contenedor.

## Salidas

- `/semantic_map`: centroides de los vóxeles con el color de su clase (`classes.yaml`) y
  el campo `label`. Usa QoS *transient local*, de modo que RViz lo recibe aunque se abra
  más tarde. Se publica cada 2 s y solo si el mapa ha cambiado.
- `/semantic/labeled_scan`: los puntos de la última nube que han caído en la foto, con su
  clase. Sirve para ver en directo si la proyección cuadra.
- Servicio `~/save_map` y guardado automático al cerrar (`save_on_shutdown`):
  - `semantic_map.ply`: x y z, RGB, `label` y `votes`. Se abre con CloudCompare, MeshLab u Open3D.
  - `semantic_map.npz`: centroides, votos por clase y puntos por vóxel, todo lo necesario
    para recalcular métricas.
  - `semantic_map_stats.json`: vóxeles por clase, confianza media, parejas procesadas y
    descartadas, y tiempo de proceso medio y p95.

## Ejecución

Dentro del contenedor de la asignatura, con el modelo preparado (`bash scripts/setup_segmentation.sh cuda`)
y la configuración de rko_lio de la Práctica I en `~/ros2_ws/oxford_spires.yaml`:

```bash
./scripts/run.sh ~/ros2_ws/1710255615_2024-03-12-15-00-16          # x0.5, cuda
./scripts/run.sh ~/ros2_ws/1710255615_2024-03-12-15-00-16 0.25 cpu # sin GPU, más lento
RKO_LIO_CONFIG=/otra/ruta.yaml RVIZ=false ./scripts/run.sh <bag>
```

El script:

1. Comprueba la bag, la configuración y el modelo, y descarga la calibración si falta.
2. Compila el paquete.
3. Lanza rko_lio y después `semantic_map.launch.py` (segmentación, mapa y RViz).
4. Espera a que el modelo esté cargado y reproduce la bag con `--clock`.
5. Al terminar, guarda el mapa. Los resultados y los logs de cada nodo quedan en
   `outputs/<fecha>/`.

Con RViz activo, el script sigue abierto hasta Ctrl+C para poder inspeccionar el mapa.

La velocidad por defecto es x0,5 porque rko_lio y la segmentación comparten la máquina. Si
el log muestra muchas parejas `sin_tf` o pocas parejas por segundo, conviene bajarla.

Sin el script, por partes:

```bash
ros2 launch rko_lio odometry.launch.py config_file:=$HOME/ros2_ws/oxford_spires.yaml \
    initialization_phase:=false publish_deskewed_scan:=true use_sim_time:=true
ros2 launch semantic_mapping semantic_map.launch.py model:=$PWD/data/models/segformer-b0-cityscapes \
    local_files_only:=true calibration_dir:=$PWD/data/calibration
ros2 bag play <bag> --clock --rate 0.5
ros2 service call /semantic_mapper_node/save_map std_srvs/srv/Trigger "{}"
```

Comprobaciones útiles durante la demo:

```bash
ros2 topic hz /rko_lio/deskewed_scan     # ~5 Hz a x0,5
ros2 topic hz /semantic/labeled_scan     # parejas procesadas
ros2 run tf2_tools view_frames           # árbol TF (odom -> base [-> pandar])
```

## Parámetros principales (`config/params.yaml`)

| Parámetro | Valor | Motivo |
|---|---|---|
| `voxel_size` | 0,10 m | detalle suficiente para fachadas y árboles sin disparar la memoria |
| `sync_slop` | 0,10 s | un periodo del LiDAR; el resto lo corrige la compensación |
| `min_range` / `max_range` | 1,5 / 40 m | quita al operador; lejos la proyección pierde precisión |
| `min_votes` | 1 | subir a 2-3 para un mapa más limpio pero menos completo |
| `publish_unlabeled` | true | muestra en gris la geometría sin clase como contexto |
| `camera` | cam0 | un nodo de segmentación por cámara (ver Parte 1) |

## Pruebas

```bash
python3 -m pytest semantic_mapping/test/test_mapping.py -v    # 14 tests, sin ROS
```

`scripts/smoke_mapper.py` lanza el nodo real por ROS con una escena sintética: TF,
paredes delante y detrás, e imagen de clases en cuadrantes. Comprueba la cadena entera
hasta `/semantic_map` y `save_map` sin bag, rko_lio ni GPU. La comprobación con datos
reales, paso a paso, está en [comprobacion.md](comprobacion.md).

Las pruebas cubren lo siguiente:

- Transformaciones y extrínseco `T_base_lidar` de `sensor.yaml`.
- Etiquetado con imagen de juguete.
- Compensación de movimiento: con un giro de 20° entre la nube y la foto, el punto cae en
  la otra mitad de la imagen si no se compensa.
- Fusión de puntos en vóxeles, votación por mayoría entre vistas, puntos no observados y
  `min_votes`.
- Crecimiento del mapa con coordenadas negativas y formato del PLY.

Coste medido de etiquetar e integrar una nube de 60 000 puntos en el peor caso: ~160 ms,
con puntos aleatorios que no se repiten y 8,7 millones de vóxeles. En la secuencia real las
nubes consecutivas se solapan, así que debería ser bastante menor. El tiempo real queda en
el log (`proceso=... ms`) y en `semantic_map_stats.json`.

## Limitaciones y trabajo futuro

- Solo se usa cam0. Ampliar a cam1/cam2 requiere un nodo de segmentación por cámara con
  tópico propio y un sincronizador por cámara.
- La pose es la de rko_lio, sin cierre de bucle. La deriva de la odometría duplica
  estructuras cuando se vuelve a pasar por el mismo sitio.
- Los objetos dinámicos (personas, coches) quedan en el mapa en los vóxeles donde estaban;
  la votación solo los diluye si ese espacio se observa después con otra clase.
- No se modela la oclusión: un punto oculto tras otro objeto desde la cámara puede recibir
  la clase del objeto delantero. Una solución sería un z-buffer por píxel.
- En los empates de votos gana la clase con ID más bajo.
