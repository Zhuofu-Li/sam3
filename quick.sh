#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=.runtime/venv/bin/python
checkpoint=/home/dataset/data/style_change/home/wlz/huggingface/sam3/sam3.pt
if [[ ! -f "$checkpoint" || ! -r "$checkpoint" ]]; then
  echo "无法读取 SAM3 权重 $checkpoint" >&2
  exit 1
fi
echo "使用权重 $checkpoint"

out="output/chunk_masks_$(date +%Y%m%d_%H%M%S)"
echo "输出目录 $out"
exec "$python" propagate_cam_masks.py "$out" --checkpoint "$checkpoint" \
  --count 5 --joint-propagation --gpus 0 1 2 3 4
