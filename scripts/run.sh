#!/usr/bin/env bash
# Comando único: compila el paquete y lanza todo el experimento.
# Uso (dentro del contenedor): ./scripts/run.sh data/bag/<secuencia>
set -euo pipefail
BAG="${1:?Uso: ./scripts/run.sh <ruta_a_la_rosbag>}"
WS="$HOME/ros2_ws"

source /opt/ros/jazzy/setup.bash
cd "$WS" && colcon build --packages-select semantic_mapping --symlink-install
source "$WS/install/setup.bash"

# TODO (Parte 3): lanzar rko_lio con la configuración de la secuencia elegida
ros2 launch semantic_mapping semantic_map.launch.py &
sleep 3
ros2 bag play "$BAG" --clock
