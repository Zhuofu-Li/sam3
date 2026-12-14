#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$project_dir"

if [[ "$(uname -s)" != Linux ]]; then
  echo "Run this script on a Linux server with an NVIDIA GPU." >&2
  exit 1
fi

for tool in git curl; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Missing prerequisite: $tool" >&2
    exit 1
  fi
done

export XDG_CACHE_HOME="$project_dir/.cache"
runtime_dir="$project_dir/.runtime"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$runtime_dir/python"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_TOKEN_PATH="$HF_HOME/token"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TMPDIR="$project_dir/.tmp"
mkdir -p -- "$XDG_CACHE_HOME" "$TMPDIR" "$runtime_dir/bin" videos output weights

# Keep generated files and Hugging Face credentials out of accidental commits.
if [[ -d .git ]]; then
  exclude_file=".git/info/exclude"
  mkdir -p .git/info
  if ! grep -Fxq '# Local SAM 3 installation' "$exclude_file" 2>/dev/null; then
    printf '\n%s\n' '# Local SAM 3 installation' \
      '/.venv/' '/.cache/' '/.tmp/' '/sam3-upstream/' \
      '/weights/' '/videos/' '/output/' >> "$exclude_file"
  fi
  if ! grep -Fxq '/.runtime/' "$exclude_file" 2>/dev/null; then
    printf '%s\n' '/.runtime/' >> "$exclude_file"
  fi
fi

uv_bin="$runtime_dir/bin/uv"
if [[ ! -x "$uv_bin" ]]; then
  echo "Installing uv in the project directory..."
  installer="$TMPDIR/uv-install.sh"
  curl --fail --silent --show-error --location https://astral.sh/uv/install.sh \
    --output "$installer"
  UV_UNMANAGED_INSTALL="$runtime_dir/bin" sh "$installer"
fi

venv_dir="$runtime_dir/venv"
python_bin="$venv_dir/bin/python"
hf_bin="$venv_dir/bin/hf"
if [[ ! -x "$python_bin" ]]; then
  echo "Installing project-local Python 3.12..."
  "$uv_bin" --no-config venv --managed-python --python 3.12 --seed "$venv_dir"
fi

echo "Installing CUDA PyTorch..."
"$python_bin" -m pip install torch==2.10.0 torchvision \
  --index-url https://download.pytorch.org/whl/cu128
"$python_bin" -c 'import torch; print(torch.zeros(1, device="cuda").device, torch.cuda.get_device_name(0))'

echo "Installing Meta SAM 3..."
if [[ ! -d sam3-upstream/.git ]]; then
  git clone https://github.com/facebookresearch/sam3.git sam3-upstream
fi
"$python_bin" -m pip install -e ./sam3-upstream \
  'setuptools<81' 'opencv-python-headless<4.12' \
  psutil einops pycocotools scipy 'av>=16' 'decord==0.6.0' --only-binary=av,decord
"$python_bin" -c 'import av, cv2; from sam3.model_builder import build_sam3_video_predictor; av.Codec("libx265", "w")'

if [[ ! -s weights/sam3.pt ]]; then
  if ! "$hf_bin" auth whoami >/dev/null 2>&1; then
    echo "Request model access at https://huggingface.co/facebook/sam3 first."
    echo "Sign in with that account and decline saving the token to Git credentials."
    "$hf_bin" auth login
  fi
  if ! "$hf_bin" download facebook/sam3 sam3.pt --local-dir weights; then
    echo "Download failed. Check model access and Hugging Face login, then rerun setup.sh." >&2
    exit 1
  fi
fi

test -s weights/sam3.pt
printf '\nSetup complete. Put your MP4 at videos/input.mp4, then run from the project directory:\n\n'
printf '%s\n' '  .runtime/venv/bin/python track_traffic_lights.py videos/input.mp4 output/traffic_lights.mp4 --checkpoint weights/sam3.pt'
