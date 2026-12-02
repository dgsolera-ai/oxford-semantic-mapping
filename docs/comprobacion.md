# Comprobación del sistema completo (partes 1, 2 y 3)

Guía para quien tenga la rosbag y el contenedor. Cada paso indica qué ejecutar, qué
debería salir y qué hacer si sale otra cosa. Conviene hacerlos **en orden**: cada paso
aísla una pieza, de modo que si falla uno se sabe dónde está el problema.

| Paso | Qué comprueba | ¿Bag? | ¿GPU? | Tiempo |
|---|---|---|---|---|
| 1 | Tests de las tres partes | no | no | 10 s |
| 2 | Nodo de la Parte 3 por ROS con datos sintéticos | no | no | 30 s |
| 3 | Proyección de la Parte 2 sobre una foto real | sí | no | 2 min |
| 4 | rko_lio solo: tópicos, frames y TF | sí | no | 2 min |
| 5 | Sistema completo con `run.sh` | sí | sí | ~10 min (x0,5) |
| 6 | Revisar el mapa guardado | no | no | 2 min |

Al final está la lista de cosas que hay que devolver a Joel.

¿Quieres hacerlo acompañado de Claude Code? Pega el prompt de
[prompt_comprobacion.md](prompt_comprobacion.md).

## 0. Preparación (una vez)

Dentro del contenedor (`docker exec -it robotica_inteligente_grado bash`):

```bash
cd ~/ros2_ws/src
git clone https://github.com/dgsolera-ai/oxford-semantic-mapping.git   # si no lo tienes ya
cd oxford-semantic-mapping
git fetch && git checkout parte3-integracion && git pull

./scripts/download_data.sh                 # calibración -> data/calibration/
bash scripts/setup_segmentation.sh cuda    # PyTorch + pesos de SegFormer (Parte 1)
ls ~/ros2_ws/oxford_spires.yaml            # config de rko_lio de la Práctica I: tiene que existir
ls ~/ros2_ws/1710255615_2024-03-12-15-00-16  # la rosbag
```

> Si `bash` da errores como `$'\r': command not found`, el repo se clonó en Windows con
> finales de línea CRLF. Clónalo dentro del contenedor, o arréglalo con
> `sed -i 's/\r$//' scripts/*.sh`.

Variables para los comandos de abajo:

```bash
export BAG=~/ros2_ws/1710255615_2024-03-12-15-00-16
export PYTHONPATH="${SEGMENTATION_DEPS:-/tmp/oxford-semantic-mapping-deps}:$PWD/semantic_mapping:${PYTHONPATH:-}"
source /opt/ros/jazzy/setup.bash
```

## 1. Tests (sin ROS ni bag)

```bash
python3 -m pytest semantic_mapping/test -v
```

✅ **28 passed**: 6 de la Parte 2 (`test_projection.py`), 8 de la Parte 1
(`test_segmentation.py`) y 14 de la Parte 3 (`test_mapping.py`).

❌ Si falla algo aquí, no sigas: es un error de código y no de datos. Pasa la salida.

## 2. Nodo de la Parte 3 por ROS, con datos sintéticos

```bash
colcon build --base-paths semantic_mapping --packages-select semantic_mapping --symlink-install
source install/setup.bash
python3 scripts/smoke_mapper.py data/calibration
```

Lanza el `semantic_mapper_node` real y otro nodo que hace de rko_lio y de segmentación. Este
segundo nodo publica la TF `odom→base`, una nube con dos paredes (delante y detrás) y una
imagen de clases partida en cuadrantes. Comprueba la sincronización, las TF, el extrínseco
`base→pandar` tomado de `sensor.yaml`, la proyección de cam0 sin espejo ni giro, la
votación, `/semantic_map` y el servicio `save_map`.

✅ Tiene que terminar así:
```
  arriba-izquierda = edificio (1)    100.0%
  arriba-derecha = vegetacion (2)    100.0%
  abajo = suelo (3)                  100.0%
  pared de detras sin clase (0)      100.0%
PASS: TF + nube + etiquetas -> semantic_mapper_node -> /semantic_map y save_map (...)
```

❌ Si falla, la integración ROS tiene un error que no depende de la bag. Pasa la salida
completa.

## 3. Parte 2 con una foto real

```bash
python3 scripts/extract_pair.py $BAG 30 data/pair
python3 scripts/overlay_pair.py data/pair data/calibration cam0
```

✅ En `info.txt`/consola:

- La nube viene de `/hesai/pandar`. **Apunta su `frame`**, porque se necesita en el paso 4.
- La diferencia nube-imagen es menor de 50 ms.
- Hay miles de puntos "dentro de la foto".
- La diferencia con OpenCV es de unos 0,000001 px.

✅ Al abrir `data/pair/overlay.png`, los puntos deben pegarse a la escena: los bordes de
las fachadas coinciden con saltos de color (de distancia) de los puntos, el suelo
aparece abajo y cerca (rojo) y nada sale girado ni en espejo. **Esta imagen sirve para
la memoria.**

❌ Si los puntos salen desplazados o girados, falla la calibración de la Parte 2, y en ese
caso fallará también todo lo siguiente. Avisa a Dennis.

## 4. rko_lio solo: tópicos, frames y TF

Primero, mira cómo está configurado:

```bash
grep -nE "frame|topic|extrinsic|deskew" ~/ros2_ws/oxford_spires.yaml
```

Apunta `base_frame` y `extrinsic_lidar2base_quat_xyzw_xyz` (si aparece).

Terminal A:
```bash
ros2 launch rko_lio odometry.launch.py config_file:=$HOME/ros2_ws/oxford_spires.yaml \
    initialization_phase:=false publish_deskewed_scan:=true rviz:=true use_sim_time:=true
```
Terminal B:
```bash
ros2 bag play $BAG --clock --rate 0.5
```
Terminal C, con la bag reproduciéndose:
```bash
ros2 topic list | grep rko_lio
ros2 topic hz /rko_lio/deskewed_scan
ros2 topic echo /rko_lio/deskewed_scan --once --field header
ros2 run tf2_tools view_frames            # genera frames_<fecha>.pdf
```

✅ Debería verse lo siguiente:

- Aparece `/rko_lio/deskewed_scan` y publica a unos 5 Hz (x0,5).
- El `frame_id` de su cabecera es el `base_frame` del yaml.
- `frames_*.pdf` contiene `odom → <base_frame>`.
- En el RViz de rko_lio la trayectoria avanza sin saltos.

❌ Problemas posibles:

- **`/rko_lio/deskewed_scan` no aparece.** rko_lio no admite el argumento en el launch.
  Añade `publish_deskewed_scan: true` a `oxford_spires.yaml` (con la misma sangría que
  el resto de parámetros) y repite.
- **El tópico tiene otro nombre.** Cambia `cloud_topic` en
  `semantic_mapping/config/params.yaml`.
- **El frame fijo no se llama `odom`.** Cambia `map_frame` en `params.yaml`.

### ¿Qué extrínseco base→LiDAR usará el mapper?

El mapper necesita pasar la nube del `base_frame` al frame del LiDAR, que es el que usa
la Parte 2. Lo decide en este orden:

1. **Parámetro manual `base_to_lidar_t_xyz_q_xyzw`** en `params.yaml`, si no es todo ceros.
2. **Identidad**, si el `frame_id` de la nube es el del LiDAR (`lidar_frame`, por defecto
   `pandar`; pon ahí el frame apuntado en el paso 3).
3. **TF `base_frame → lidar_frame`**, si alguien la publica.
4. **`T_base_lidar` de `sensor.yaml`**: el LiDAR 12,4 cm por encima de la base y girado 180° en Z.

Cuándo hay que tocar algo:

- **`base_frame` del yaml igual al frame del paso 3.** Pon ese nombre en `lidar_frame` y
  se usará la identidad.
- **`extrinsic_lidar2base_quat_xyzw_xyz` del yaml distinto de
  `[0, 0, 1, 0, 0, 0, 0.124]`** (es el valor de `sensor.yaml` en el orden de rko_lio). Copia
  el del yaml en `base_to_lidar_t_xyz_q_xyzw`, pero **reordenado**: rko_lio usa
  `[qx, qy, qz, qw, x, y, z]` y nuestro parámetro usa `[x, y, z, qx, qy, qz, qw]`.

## 5. Sistema completo

Cierra todo lo del paso 4 y luego:

```bash
./scripts/run.sh $BAG 0.5 cuda
```

`run.sh` hace lo siguiente:

- Compila.
- Lanza rko_lio, la segmentación, el mapper y RViz.
- Espera a que el modelo esté cargado.
- Reproduce la bag.
- Guarda el mapa.

Los logs van a `outputs/<fecha>/`. En otra terminal:

```bash
tail -f outputs/*/semantic_map.log | grep -E "listo|ready|Extrínseco|parejas|ERROR|WARN"
```

✅ En el log tienen que aparecer, en este orden:

1. `semantic_mapper_node listo` y `Segmentation ready:`.
2. `Extrínseco <base_frame> -> pandar: ...`. **Apunta qué opción ha usado.**
3. Cada pocos segundos, una línea de progreso:
   ```
   parejas=40 vóxeles=... puntos_en_foto=25% dt_nube_img=20ms proceso=90ms (media ...) sin_tf=0 sin_compensar=1
   ```

Cómo leer esa línea:

| Campo | Valor esperado | Si no |
|---|---|---|
| `parejas` | sube continuamente | no llegan nubes o etiquetas (ver abajo) |
| `puntos_en_foto` | 15-40 % (cam0 ve un sector de la nube de 360°) | cerca de 0 % significa extrínseco mal |
| `dt_nube_img` | < 100 ms | — |
| `proceso` | menor que el periodo real de las parejas | bajar la velocidad de la bag |
| `sin_tf` | 0 o muy bajo | `map_frame` mal o rko_lio va retrasado |
| `sin_compensar` | bajo | subir `tf_timeout` |

✅ En RViz:

- La nube etiquetada actual (puntos gruesos) aparece **delante** de la flecha de la
  trayectoria.
- Los colores caen sobre su objeto: fachadas en rojo, árboles y arbustos en verde, suelo
  en marrón, personas en amarillo, vehículos en azul y lo demás en gris.
- El mapa crece y las fachadas de pasadas distintas no salen duplicadas.

Para comprobarlo, compara con la foto de la cámara: en RViz añade un display *Image* con
`/alphasense_driver_ros/cam0/debayered/image/compressed` y transporte *compressed*.

❌ Problemas posibles:

- **`parejas` no sube y `sin_tf` tampoco.** No se emparejan nube y etiquetas. Comprueba
  con `ros2 topic hz /semantic/labels` y `ros2 topic hz /rko_lio/deskewed_scan`. Si los
  dos publican, sube `sync_slop` a 0.15.
- **Colores desplazados, del revés o `puntos_en_foto` cerca de 0 %.** El extrínseco es
  incorrecto: revisa el apartado del paso 4.
- **rko_lio avisa de que descarta frames o todo va lento.** Usa `./scripts/run.sh $BAG 0.25 cuda`.

Capturas para la memoria:

- RViz con el mapa al final.
- Un primer plano de la nube etiquetada junto a la imagen de la cámara.

## 6. Revisar el mapa guardado

Cuando acabe la bag, el script guarda en `outputs/<fecha>/`:

```bash
cat outputs/*/semantic_map_stats.json
```

✅ Lo esperado en el JSON:

- `voxels_per_class` tiene valores altos en 1 (edificio), 2 (vegetación) y 3 (suelo), y
  bajos en 4 y 5.
- `pairs_processed` es de cientos.
- `pairs_skipped_no_tf` es aproximadamente 0.
- `time_ms_mean` es razonable, con `time_ms_p95` del mismo orden.

`semantic_map.ply` se abre con CloudCompare o MeshLab y tiene los colores por clase, más
los campos `label` y `votes`. `semantic_map.npz` es para la evaluación de Paulino:
contiene centroides, votos por clase y puntos por vóxel.

## Qué devolver a Joel

1. La salida de los pasos 1 y 2 (o "PASS").
2. El `frame` de `/hesai/pandar` (paso 3), el `base_frame` y el extrínseco del yaml (paso
   4), y el `frames_*.pdf`.
3. La línea `Extrínseco ...` y las últimas líneas `parejas=...` del log.
4. `outputs/<fecha>/semantic_map_stats.json`, `semantic_map.log` y `rko_lio.log`.
5. Capturas de `overlay.png` y de RViz.

## Revisión de coherencia entre partes (hecha al integrar la Parte 3)

| Punto | Parte 1 | Parte 2 | Parte 3 | Estado |
|---|---|---|---|---|
| Resolución de la imagen de clases | 1440×1080, sin recortar | `width/height` de `sensor.yaml`: 1440×1080 | comprueba que coinciden y rechaza si no | ✅ |
| Formato | `mono8`, `step` = ancho | `label_image[v, u]` | lee respetando `step` | ✅ |
| IDs de clase | 0-5 de `classes.yaml` | lee el ID del píxel | colores y nombres de `classes.yaml` | ✅ |
| Tiempo | copia la cabecera original de la cámara | — | sincroniza por esos `stamp` y compensa el desfase con TF | ✅ |
| QoS | entrada BEST_EFFORT con depth 1; salida RELIABLE con depth 5 | — | suscripción RELIABLE (compatible) y cola de 30 | ✅ |
| Calibración | `fisheye.py` (solo experimentos) | `T_cam_lidar` y Kannala-Brandt, igual que `cv2.fisheye` | la usa sin cambios | ✅ |
| Los dos ficheros de calibración | — | `cam-lidar-imu.yaml` y `sensor.yaml` | se ha comprobado que dan la **misma** `T_cam_lidar` para cam0, cam1 y cam2 | ✅ |
| Orientación | — | — | con `T_base_lidar`, cam0 mira a +X de la base (delante), cam1 a +Y (izquierda) y cam2 a −Y (derecha), como dicen sus etiquetas | ✅ |
| Frame de los puntos | — | espera el frame del LiDAR | rko_lio da la nube en `base`; se convierte (paso 4) | ✅ |
| Interfaz del esqueleto | — | — | `/rko_lio/frame` + TF `odom→pandar` no existían en rko_lio: corregido a `/rko_lio/deskewed_scan` + `odom→base` | ✅ corregido |

Observación menor: `download_data.sh` descarga `sensor.yaml` de la rama `main` del
repositorio de Oxford, no de una versión fija. Si algún día cambia, el test
`test_igual_que_opencv_con_la_calibracion_real` lleva una copia de cam0 para comparar.
