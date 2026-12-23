#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
runtime=".venv/bin/python"
if [[ ! -x "$runtime" ]]; then
  echo "Jagah needs its Python environment first. Run these once, in this folder:"
  echo "  python3 -m venv .venv"
  echo "  .venv/bin/pip install ultralytics opencv-python matplotlib"
  exit 1
fi
echo "Allow camera access if macOS asks. Start with an empty chair."
export YOLO_CONFIG_DIR="$PWD/runs/yolo-config"
export MPLCONFIGDIR="$PWD/runs/matplotlib-config"
export PATH="/opt/homebrew/bin:$PATH"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
take=$(mktemp -d "$PWD/runs/mac-XXXXXX")
"$runtime" jagah/jagah.py --source 0 --device cpu --zones jagah/mac_zone.json \
  --duration 60 --limit 20 --video-fps 10 --countdown 8 --demo-cues --show --out "$take"
run_dir=("$take"/*/)
"$runtime" tools/finish_demo.py "${run_dir[0]}"
