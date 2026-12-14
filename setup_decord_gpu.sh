#!/usr/bin/env bash
# Run from an existing project installation. No sudo or system installs.
set -euo pipefail
cd "$(dirname "$0")"
root="$(pwd -P)"
venv="$root/.runtime/venv"
py="$venv/bin/python"
export TMPDIR="$root/.tmp" XDG_CACHE_HOME="$root/.cache" PIP_CACHE_DIR="$root/.cache/pip"
export CUDA_CACHE_PATH="$root/.cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$PIP_CACHE_DIR"
[[ -x "$py" ]] || { echo 'Run bash setup.sh first.' >&2; exit 1; }

check_gpu() {
  "$py" - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import av
import numpy as np
from decord_input import open_gpu_reader

with TemporaryDirectory() as folder:
    video = str(Path(folder)/"probe.mp4")
    with av.open(video, mode="w") as out:
        stream = out.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        for i in range(8):
            frame = av.VideoFrame.from_ndarray(np.full((240,320,3), i*20, np.uint8), format="rgb24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    reader = open_gpu_reader(video)
    for i in range(8):
        frame = reader.next()
        if frame.ctx.device_type != 2 or abs(float(frame.asnumpy().mean()) - i*20) > 6:
            raise RuntimeError("Decord CUDA probe failed")
    print("Decord GPU H.264 decode OK (8 frames)")
PY
}

ffmpeg_ready() {
  local prefix="$1" lib
  for lib in avcodec avformat avutil avdevice avfilter swresample; do
    [[ -f "$prefix/include/lib$lib/$lib.h" && -f "$prefix/lib/lib$lib.so" ]] || return 1
  done
  [[ -e "$prefix/lib/libavcodec.so.58" ]]
}

prepare_ffmpeg() {
  # This Decord revision uses FFmpeg 4's AVCodec ** API.
  local prefix="$root/.runtime/ffmpeg-conda" candidate
  if [[ -n "${FFMPEG_DIR:-}" ]]; then
    if ! ffmpeg_ready "$FFMPEG_DIR"; then
      echo "FFMPEG_DIR=$FFMPEG_DIR needs FFmpeg 4 headers and shared libraries (libavcodec.so.58). Unset it for auto detection." >&2
      exit 1
    fi
    FFMPEG_DIR="$(cd "$FFMPEG_DIR" && pwd -P)"
    return
  fi
  for candidate in "$root/.runtime/ffmpeg-4.4.9" "$prefix" "${CONDA_PREFIX:-}"; do
    if [[ -n "$candidate" ]] && ffmpeg_ready "$candidate"; then
      echo "Reusing FFmpeg 4: $candidate"
      FFMPEG_DIR="$candidate"
      return
    fi
  done
  if command -v pkg-config >/dev/null && pkg-config --exists \
      'libavcodec >= 58' 'libavcodec < 59' libavformat libavutil libavdevice libavfilter libswresample; then
    echo "Using FFmpeg 4 development libraries from pkg-config"
    return
  fi
  local conda_bin="${CONDA_EXE:-conda}"
  if ! command -v "$conda_bin" >/dev/null; then
    echo "No FFmpeg 4 development libraries or conda found. Set FFMPEG_DIR or CONDA_EXE. No FFmpeg source build will be started." >&2
    exit 1
  fi
  echo "Installing prebuilt FFmpeg 4.4.2 in $prefix (no FFmpeg compilation)"
  export CONDA_PKGS_DIRS="$root/.cache/conda-pkgs"
  "$conda_bin" create -y --prefix "$prefix" --override-channels -c conda-forge \
    --no-default-packages "ffmpeg=4.4.2"
  if ! ffmpeg_ready "$prefix"; then
    echo "Missing FFmpeg 4 headers or libraries under $prefix" >&2
    exit 1
  fi
  FFMPEG_DIR="$prefix"
}

if check_gpu > "$TMPDIR/decord-probe.log" 2>&1; then
  cat "$TMPDIR/decord-probe.log"
  exit 0
fi
echo "Checking NVIDIA video driver before installing anything..."
NVCUVID_LIB=$("$py" - "${NVCUVID_LIB:-libnvcuvid.so.1}" <<'PY'
import ctypes
import os
import sys
try:
    driver = ctypes.CDLL(sys.argv[1])
    driver.cuvidCreateDecoder
except (OSError, AttributeError) as exc:
    raise SystemExit(f"NVDEC unavailable: {exc}. Expose NVIDIA video driver libraries in the container before building Decord.")
with open("/proc/self/maps") as maps:
    for line in maps:
        fields = line.strip().split(maxsplit=5)
        if len(fields) == 6 and "libnvcuvid.so" in fields[5] and os.path.isfile(fields[5]):
            print(fields[5])
            break
    else:
        raise SystemExit("Cannot resolve NVDEC driver library path.")
PY
)
echo "NVDEC library: $NVCUVID_LIB"
if [[ -n "${DECORD_GPU_WHEEL:-}" ]]; then
  "$py" -m pip install --no-deps --force-reinstall "$DECORD_GPU_WHEEL"
else
  if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
  fi
  for tool in git nvcc make c++; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. Provide a CUDA build environment or DECORD_GPU_WHEEL." >&2; exit 1; }
  done
  cuda="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}"
  "$py" -m pip install 'cmake>=3.24,<4' wheel 'setuptools<81'
  src="$root/.runtime/decord-src"
  if [[ ! -d "$src/.git" ]]; then
    git clone --recursive https://github.com/dmlc/decord.git "$src"
  fi
  git -C "$src" submodule update --init --recursive
  git -C "$src" rev-parse HEAD
  prepare_ffmpeg
  opts=(-DUSE_CUDA="$cuda" -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_BUILD_TYPE=Release)
  if [[ -n "${FFMPEG_DIR:-}" ]]; then
    echo "FFMPEG_DIR=$FFMPEG_DIR"
    export PKG_CONFIG_PATH="$FFMPEG_DIR/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    opts+=(-DFFMPEG_DIR="$FFMPEG_DIR" -DCMAKE_BUILD_RPATH="$FFMPEG_DIR/lib")
  fi
  opts+=(-DCUDA_NVCUVID_LIBRARY="$NVCUVID_LIB")
  echo "Building CUDA Decord..."
  export PATH="$venv/bin:$PATH"
  cmake --fresh -S "$src" -B "$src/build" "${opts[@]}"
  cmake --build "$src/build" --parallel "${BUILD_JOBS:-4}"
  "$py" -m pip install --no-build-isolation --no-deps --force-reinstall "$src/python"
fi
check_gpu
