#!/usr/bin/env bash
# Descarga la calibracion del Oxford Spires Dataset en data/calibration/.
#
# Uso (desde la carpeta del repositorio):
#   ./scripts/download_data.sh
#
# La rosbag NO se descarga aqui (pesa ~11 GB). Usamos la secuencia de Keble College
# del 12/03/2024 que ya teniamos de la Practica I:
#   ~/ros2_ws/1710255615_2024-03-12-15-00-16
set -euo pipefail

CALIB_DIR="data/calibration"
mkdir -p "$CALIB_DIR"

# Extrinsecos: T_cam_lidar de cada camara (cam0 delantera, cam1 izquierda, cam2 derecha)
curl -fL -o "$CALIB_DIR/cam-lidar-imu.yaml" \
  https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/resolve/main/calibration/cam-lidar-imu.yaml

# Intrinsecos (fx, fy, cx, cy), distorsion ojo de pez (k1..k4) y tamano de imagen
curl -fL -o "$CALIB_DIR/sensor.yaml" \
  https://raw.githubusercontent.com/ori-drs/oxford_spires_dataset/main/configs/sensor.yaml

echo
echo "Calibracion descargada en $CALIB_DIR/:"
ls -l "$CALIB_DIR"
