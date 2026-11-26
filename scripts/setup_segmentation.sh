#!/usr/bin/env bash
# Run inside the course Docker. Keep Python dependencies on its Linux filesystem.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE="${1:-cuda}"
DEPS="${SEGMENTATION_DEPS:-/tmp/oxford-semantic-mapping-deps}"
case "$DEVICE" in
  cuda) INDEX=https://download.pytorch.org/whl/cu124 ;;
  cpu) INDEX=https://download.pytorch.org/whl/cpu ;;
  *) echo 'Usage: bash scripts/setup_segmentation.sh [cuda|cpu]' >&2; exit 2 ;;
esac
python3 -m pip install --target "$DEPS" torch==2.6.0 --index-url "$INDEX"
python3 -m pip install --target "$DEPS" --upgrade -r "$REPO/requirements-segmentation.txt"
export PYTHONPATH="$DEPS:${PYTHONPATH:-}"
python3 "$REPO/scripts/download_model.py" --output "$REPO/data/models/segformer-b0-cityscapes"
echo "Prepared. Run: bash scripts/run_segmentation.sh /path/to/bag"
