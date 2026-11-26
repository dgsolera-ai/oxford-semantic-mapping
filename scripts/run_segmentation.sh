#!/usr/bin/env bash
# Standalone Part 1 demo, waits for model readiness before playing the bag.
set -eo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BAG="${1:?Usage: bash scripts/run_segmentation.sh BAG [RATE] [cuda|cpu]}"
RATE="${2:-0.25}"
DEVICE="${3:-cuda}"
DEPS="${SEGMENTATION_DEPS:-/tmp/oxford-semantic-mapping-deps}"
test -e "$BAG" || { echo "Bag not found: $BAG" >&2; exit 2; }
MODEL="$REPO/data/models/segformer-b0-cityscapes"
test -f "$MODEL/config.json" || { echo 'Run setup_segmentation.sh first' >&2; exit 2; }
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="$DEPS:${PYTHONPATH:-}"
cd "$REPO"
colcon build --base-paths semantic_mapping --packages-select semantic_mapping --symlink-install
source install/setup.bash
mkdir -p outputs
ros2 run semantic_mapping segmentation_node --ros-args \
  --params-file semantic_mapping/config/params.yaml \
  -p model:="$MODEL" -p device:="$DEVICE" -p local_files_only:=true > outputs/segmentation-node.log 2>&1 &
NODE_PID=$!
cleanup() { kill "$NODE_PID" 2>/dev/null || true; wait "$NODE_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
READY=0
for ((i=0; i<180; i++)); do
  if grep -q 'Segmentation ready:' outputs/segmentation-node.log; then READY=1; break; fi
  if ! kill -0 "$NODE_PID" 2>/dev/null; then cat outputs/segmentation-node.log; exit 1; fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then echo 'Model startup timed out'; cat outputs/segmentation-node.log; exit 1; fi
ros2 bag play "$BAG" --clock --rate "$RATE"
