#!/usr/bin/env bash
# Comando único: compila el paquete y lanza el experimento completo
#   rko_lio + segmentación + mapa semántico + RViz + reproducción de la rosbag.
#
# Uso (dentro del contenedor, desde cualquier carpeta):
#   ./scripts/run.sh <ruta_a_la_rosbag> [RATE] [cuda|cpu]
#   ./scripts/run.sh ~/ros2_ws/1710255615_2024-03-12-15-00-16 0.5 cuda
#
# Variables opcionales:
#   RKO_LIO_CONFIG  config de rko_lio de la Práctica I (por defecto ~/ros2_ws/oxford_spires.yaml)
#   RVIZ=false      sin interfaz gráfica (guarda el mapa y termina al acabar la bag)
#   SEGMENTATION_DEPS  dependencias de Python de la Parte 1 (scripts/setup_segmentation.sh)
#
# Resultado en outputs/<fecha>/: semantic_map.ply/.npz/_stats.json y los logs de cada nodo.
set -eo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BAG="${1:?Uso: ./scripts/run.sh <ruta_a_la_rosbag> [RATE] [cuda|cpu]}"
RATE="${2:-0.5}"
DEVICE="${3:-cuda}"
RKO_LIO_CONFIG="${RKO_LIO_CONFIG:-$HOME/ros2_ws/oxford_spires.yaml}"
RVIZ="${RVIZ:-true}"
DEPS="${SEGMENTATION_DEPS:-/tmp/oxford-semantic-mapping-deps}"
MODEL="$REPO/data/models/segformer-b0-cityscapes"
OUT="$REPO/outputs/$(date +%Y%m%d-%H%M%S)"

# ---------------------------------------------------------------- comprobaciones
BAG="$(cd -- "$(dirname -- "$BAG")" && pwd)/$(basename -- "$BAG")"
test -e "$BAG" || { echo "No existe la rosbag: $BAG" >&2; exit 2; }
test -f "$RKO_LIO_CONFIG" || {
  echo "No existe la configuración de rko_lio: $RKO_LIO_CONFIG" >&2
  echo "Copia oxford_spires.yaml de la Práctica I ahí o usa RKO_LIO_CONFIG=/ruta/al/yaml" >&2
  exit 2; }
test -f "$MODEL/config.json" || { echo 'Falta el modelo: bash scripts/setup_segmentation.sh cuda' >&2; exit 2; }
cd "$REPO"
test -f data/calibration/sensor.yaml || bash scripts/download_data.sh

# Fast DDS con memoria compartida grande: sin esto rko_lio pierde ~85 % de las nubes
# (ver scripts/fastdds_grande.xml). Lo heredan todos los procesos que lanza este script.
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/scripts/fastdds_grande.xml}"

# --------------------------------------------------------------------- compilar
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="$DEPS:${PYTHONPATH:-}"
colcon build --base-paths semantic_mapping --packages-select semantic_mapping --symlink-install
source install/setup.bash
mkdir -p "$OUT"

PIDS=()
cleanup() {
  # SIGTERM: ros2 launch lo propaga a sus nodos (el mapper guarda el mapa al cerrarse).
  # SIGINT no sirve: en un script los procesos en segundo plano lo ignoran.
  for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  echo "Resultados y logs en $OUT"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

wait_for() {  # wait_for <log> <texto> <segundos> <pid>
  for ((i = 0; i < $3; i++)); do
    grep -q "$2" "$1" 2>/dev/null && return 0
    kill -0 "$4" 2>/dev/null || { echo "Ha fallado un proceso, ver $1" >&2; tail -n 30 "$1" >&2; exit 1; }
    sleep 1
  done
  echo "Tiempo agotado esperando '$2' en $1" >&2; tail -n 30 "$1" >&2; exit 1
}

# ------------------------------------------------------------------------ lanzar
echo "[1/4] rko_lio ($RKO_LIO_CONFIG)"
ros2 launch rko_lio odometry.launch.py config_file:="$RKO_LIO_CONFIG" \
  initialization_phase:=false publish_deskewed_scan:=true rviz:=false use_sim_time:=true \
  > "$OUT/rko_lio.log" 2>&1 &
PIDS+=($!)

echo "[2/4] segmentación + mapa semántico (logs en $OUT)"
ros2 launch semantic_mapping semantic_map.launch.py \
  model:="$MODEL" local_files_only:=true device:="$DEVICE" \
  calibration_dir:="$REPO/data/calibration" save_path:="$OUT/semantic_map.ply" rviz:="$RVIZ" \
  > "$OUT/semantic_map.log" 2>&1 &
LAUNCH_PID=$!
PIDS+=($LAUNCH_PID)
wait_for "$OUT/semantic_map.log" 'semantic_mapper_node listo' 60 "$LAUNCH_PID"
wait_for "$OUT/semantic_map.log" 'Segmentation ready:' 180 "$LAUNCH_PID"

echo "[3/4] reproduciendo la rosbag a x$RATE"
ros2 bag play "$BAG" --clock --rate "$RATE"

echo "[4/4] guardando el mapa"
sleep 3   # deja terminar las últimas segmentaciones
ros2 service call /semantic_mapper_node/save_map std_srvs/srv/Trigger "{}" || true
grep -E 'parejas=' "$OUT/semantic_map.log" | tail -n 1 || true

if [ "$RVIZ" = "true" ]; then
  echo "Bag terminada. El mapa sigue en RViz; Ctrl+C para cerrar todo."
  while true; do sleep 1; done
fi
