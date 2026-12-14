#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
out="output/frame_diff_$(date +%Y%m%d_%H%M%S)"
echo "输出目录 $out"

exec .runtime/venv/bin/python pick_frame_diff.py "$out" \
  --gpus 0 1 2 3 4 \
  --run
