# 用 SAM 3 检测和跟踪视频里的红绿灯

`track_traffic_lights.py` 使用 Meta 的预训练 SAM 3 和 `traffic light` 文本提示。输入为 MP4，输出为叠加灯头检测框和轨迹 ID 的无声 MP4。框统一为黄色，本示例只检测和跟踪灯头。

## 1. 检查服务器环境

下面的命令适用于有 NVIDIA GPU 的 Linux 服务器，需要 Git、Python 3.12 和可用的 Python `venv` 模块。PyTorch 安装命令使用 Meta 示例里的 CUDA 12.8 软件包，先确认服务器驱动支持该版本。 [Meta 官方安装说明](https://github.com/facebookresearch/sam3#installation)

```bash
nvidia-smi
python3.12 --version
```

## 2. 下载代码并安装依赖

从你想存放项目的目录执行以下命令。Python 环境、SAM 3 源码、安装临时文件和下载缓存均放在克隆后的项目目录里。

```bash
git clone https://github.com/Zhuofu-Li/sam3.git
cd sam3

export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache"
export TMPDIR="$PWD/.tmp"
mkdir -p "$TMPDIR" videos output weights

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.10.0 torchvision \
  --index-url https://download.pytorch.org/whl/cu128

git clone https://github.com/facebookresearch/sam3.git sam3-upstream
python -m pip install -e ./sam3-upstream \
  'setuptools<81' 'opencv-python-headless<4.12' \
  psutil einops pycocotools scipy
```

OpenCV 使用适合无桌面服务器的版本，并限制版本以兼容 SAM 3 要求的 NumPy 1.x。安装后检查模型模块能否导入，以及 PyTorch 能否在 GPU 上创建张量。预期打印 `cuda:0` 和 GPU 名称。 [SAM 3 依赖配置](https://github.com/facebookresearch/sam3/blob/main/pyproject.toml)

```bash
python -c 'import torch, cv2; from sam3.model_builder import build_sam3_video_predictor; print(torch.zeros(1, device="cuda").device, torch.cuda.get_device_name(0))'
```

## 3. 下载预训练权重

登录 Hugging Face 并申请 `facebook/sam3` 的访问权限。取得权限后，在终端用同一账号的读取令牌登录。若询问是否把令牌添加到 Git 凭据，选择否。权重约 3.45 GB，下载后保存在 `weights/sam3.pt`。请将含登录凭据的 `.cache/` 留在服务器本地。 [SAM 3 权重页面](https://huggingface.co/facebook/sam3/tree/main)

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir ./weights
ls -lh ./weights/sam3.pt
```

## 4. 运行红绿灯检测

把待检测视频上传为项目下的 `videos/input.mp4`。首次建议用一段能清楚看到路口灯头的短片。保持当前目录为项目根目录，执行：

```bash
source .venv/bin/activate

python track_traffic_lights.py \
  videos/input.mp4 output/traffic_lights.mp4 \
  --checkpoint weights/sam3.pt
```

成功后，终端会打印结果路径和有检测结果的帧数。打开 `output/traffic_lights.mp4`，检查灯头周围的黄色框、`ID` 标签，以及同一盏灯在连续帧中的 ID 是否一致。再次运行时请换一个输出文件名，脚本会拒绝覆盖已有文件。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| CUDA 检查失败 | 先确认 `nvidia-smi` 能看到 GPU，再确认已激活 `.venv`，且安装了 CUDA 版 PyTorch。容器或调度任务也需要分配 GPU。 |
| 下载返回 401 或 403 | 检查 Hugging Face 网页上是否已获得模型访问权限，以及 CLI 登录的账号是否一致。 |
| 权重文件不存在 | 从项目根目录运行命令，确认 `weights/sam3.pt` 已完整下载。 |
| 内存或显存不足 | 先截取几秒的输入视频，验证流程后再处理更长的片段。 |
| 导出的视频没有框 | 查看终端报告的检测帧数，并用灯头清晰、占画面较大的片段复测。 |
