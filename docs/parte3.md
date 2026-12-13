# Parte 3 · Integración en ROS 2 y mapa 3D

Responsable: Joel Expósito Bajo. Une la segmentación de Carlos (Parte 1), la proyección de
Dennis (Parte 2) y la odometría de rko_lio en un mapa 3D etiquetado. También incluye la
ejecución con un único comando. Lo que se guarda al final sirve de entrada a la evaluación
de Paulino (Parte 4).

## Arquitectura

```
rosbag ──/hesai/pandar, /alphasense_driver_ros/imu──► rko_lio ──/rko_lio/frame (frame pandar)───────┐
   │                                                     └──TF odom→pandar, /rko_lio/odom            │
   │                                                                                                 ▼
   └──/alphasense_driver_ros/cam0/.../compressed──► segmentation_node ──/semantic/labels (mono8)──► semantic_mapper_node
                                                                                                     │
                                         /semantic_map  (PointCloud2 x y z rgb label, frame odom) ◄──┤
                                         /semantic/labeled_scan (última nube etiquetada)        ◄──┤
                                         ~/save_map  (std_srvs/Trigger → PLY + NPZ + JSON)      ◄──┘
```

| Nodo | Paquete | Entradas | Salidas |
|---|---|---|---|
| `rko_lio` | rko_lio (apt) | `/hesai/pandar`, IMU | `/rko_lio/frame`, `/rko_lio/odom`, TF `odom→pandar` |
| `segmentation_node` | semantic_mapping | imagen comprimida de cam0 | `/semantic/labels` |
| `semantic_mapper_node` | semantic_mapping | nube corregida, `/semantic/labels`, TF | `/semantic_map`, `/semantic/labeled_scan`, servicio `~/save_map` |
| `rviz2` | rviz2 | `/semantic_map`, `/semantic/labeled_scan`, `/rko_lio/odom`, TF | — |

Solo se usan interfaces estándar (`sensor_msgs/PointCloud2`, `sensor_msgs/Image`,
`std_srvs/Trigger`, TF2).

### Nube corregida de rko_lio y frames

Con `publish_deskewed_scan:=true`, la versión de rko_lio del contenedor publica la nube
corregida en **`/rko_lio/frame`** (lo dice su log de arranque: *Publishing deskewed_cloud to
rko_lio/frame*). La documentación web habla de `rko_lio/deskewed_scan`, que corresponde a otra
versión; por eso el tópico es un parámetro (`cloud_topic`).

La nube llega en el `base_frame` de rko_lio. En nuestra configuración (`oxford_spires.yaml`)
`base_frame` es el propio LiDAR (`pandar`, extrínseco identidad), así que la TF es
`odom → pandar` y la nube ya está en el frame que espera `projection.py`. Se comprobó con la
bag real (`ros2 topic echo /rko_lio/frame --once --field header` y `view_frames`).

Si se usara otro `base_frame`, el nodo pasa los puntos al LiDAR igualmente: usa la TF
`base → pandar` si existe; si no, toma `T_base_lidar` de `sensor.yaml` (el LiDAR está 12,4 cm
por encima y girado 180° en Z), o el parámetro `base_to_lidar_t_xyz_q_xyzw`
(`[x, y, z, qx, qy, qz, qw]`; con ceros no se usa). El log indica qué opción se ha usado
(`Extrínseco ... -> pandar: ...`).

## Qué hace el nodo con cada pareja (nube, imagen de clases)

1. **Emparejamiento.** A cada nube se le asigna la imagen de clases con el *timestamp* de
   adquisición más cercano (las etiquetas llevan la cabecera original de la cámara). El nodo
   guarda las últimas `sync_queue_size = 30` imágenes; si todavía no ha llegado ninguna
   posterior a la nube, la nube espera, porque la más cercana puede seguir en la GPU. Si la
   mejor está a más de `sync_slop = 0,1 s`, la nube se descarta (`sin_imagen`). Con la cámara
   a 20 Hz la diferencia queda por debajo de 25 ms. Sustituye a
   `message_filters.ApproximateTimeSynchronizer`, que empareja en cuanto llega un mensaje y,
   como la segmentación tarda más que rko_lio, cogía una imagen anterior a la buena
   (50-90 ms de diferencia).
2. **Filtro de rango.** Se descartan los puntos a menos de 1,5 m, que corresponden al equipo
   y al operador, y los que están a más de 40 m, donde un pequeño error de calibración o de
   pose desplaza mucho el píxel.
3. **Al mapa.** Los puntos se transforman a `odom` con la pose de rko_lio en el instante de la nube.
4. **Compensación de movimiento.** La cámara (20 Hz) y el LiDAR (10 Hz) no disparan a la
   vez, y entre las dos medidas el sensor sigue moviéndose. El nodo vuelve a llevar los
   puntos de `odom` al LiDAR, pero con la pose **en el instante de la foto**; TF interpola
   entre dos poses de rko_lio. Con un desfase de 50 ms y un giro de 30°/s, el error sería
   de 1,5°, unos 18 px en el centro de la imagen. La consulta a TF no espera: si todavía no
   tiene esa pose (la foto puede ser unos ms posterior a la nube), se usa la de la nube y se
   contabiliza en `sin_compensar`.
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

El script activa el perfil de Fast DDS `scripts/fastdds_grande.xml`: con la configuración
por defecto, las nubes del Hesai (> 1 MB) no caben en los segmentos de memoria compartida
de 512 KB y, como rko_lio las pide *best effort*, se perdía ~85 %. Con segmentos de 64 MB
llegan todas. Si se lanzan los nodos a mano, hay que exportar antes
`FASTRTPS_DEFAULT_PROFILES_FILE=$PWD/scripts/fastdds_grande.xml` en cada terminal.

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

Sin el script, por partes (en cada terminal, el `export` de Fast DDS de arriba):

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
ros2 topic hz /rko_lio/odom              # ~5 Hz a x0,5 (mensaje pequeño)
ros2 topic hz /semantic/labeled_scan     # parejas procesadas
ros2 run tf2_tools view_frames           # árbol TF (odom -> pandar)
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
hasta `/semantic_map` y `save_map` sin bag, rko_lio ni GPU. La comprobación con la bag
completa y sus resultados están en la memoria.

Las pruebas cubren lo siguiente:

- Transformaciones y extrínseco `T_base_lidar` de `sensor.yaml`.
- Etiquetado con imagen de juguete.
- Compensación de movimiento: con un giro de 20° entre la nube y la foto, el punto cae en
  la otra mitad de la imagen si no se compensa.
- Fusión de puntos en vóxeles, votación por mayoría entre vistas, puntos no observados y
  `min_votes`.
- Crecimiento del mapa con coordenadas negativas y formato del PLY.

Coste medido de etiquetar e integrar una nube de 60 000 puntos en el peor caso sintético:
~160 ms, con puntos aleatorios que no se repiten y 8,7 millones de vóxeles. Con la bag real
completa: **29 ms de media y 39 ms en el p95**, 3005 de 3007 nubes procesadas
(`semantic_map_stats.json`).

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
