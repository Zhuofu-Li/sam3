# 用 SAM 3 检测和跟踪视频里的红绿灯

`track_traffic_lights.py` 使用 Meta 的预训练 SAM 3 和 `traffic light` 文本提示。输入为 MP4，输出为叠加灯头检测框和轨迹 ID 的无声 MP4。框统一为黄色，本示例只检测和跟踪灯头。

导出时优先使用与输入相同的视频编码（H.264、H.265、MPEG-4 Part 2、AV1 或 VP9）。遇到其他编码或原编码不可用时，输出 H.265（HEVC）。画框会重新编码视频，输出按输入标称帧率写为恒定帧率，编码参数和可变帧率的逐帧时间戳可能与原视频不同。

## 1. 检查服务器环境

下面的命令适用于有 NVIDIA GPU 的 Linux 服务器，需要 Bash、Git、curl 和支持 CUDA 12.8 的 NVIDIA 驱动。安装脚本用 uv 下载 Python 3.12，整个过程可以用普通用户运行。 [Meta 官方安装说明](https://github.com/facebookresearch/sam3#installation) · [uv 的 Python 安装说明](https://docs.astral.sh/uv/guides/install-python/)

```bash
nvidia-smi
git --version
curl --version
```

## 2. 下载代码并安装依赖

从你想存放项目的目录执行以下命令。已有本仓库的副本时，在项目根目录运行 `git pull --ff-only`，然后执行 `bash setup.sh`。

```bash
git clone https://github.com/Zhuofu-Li/sam3.git
cd sam3

bash setup.sh
```

脚本把 uv、Python 3.12 和虚拟环境装到 `.runtime/`，把 Meta SAM 3 源码放到 `sam3-upstream/`，缓存和安装临时文件分别放到 `.cache/` 和 `.tmp/`。它会安装 CUDA 12.8 版 PyTorch、在 GPU 上创建张量，并检查 SAM 3 能否导入。已有的旧版 `.venv/` 可以保留，新命令使用 `.runtime/venv/bin/python`。

```bash
.runtime/venv/bin/python --version
.runtime/venv/bin/python -c 'import torch; print(torch.zeros(1, device="cuda").device, torch.cuda.get_device_name(0))'
```

## 3. 下载预训练权重

首次安装前，请在 Hugging Face 网页申请 `facebook/sam3` 的访问权限。安装脚本会在需要时提示登录并下载约 3.45 GB 的 `sam3.pt`。若询问是否把令牌添加到 Git 凭据，选择否。请将含登录凭据的 `.cache/` 留在服务器本地。 [SAM 3 权重页面](https://huggingface.co/facebook/sam3/tree/main)

```bash
ls -lh ./weights/sam3.pt
```

## 4. 运行红绿灯检测

把待检测视频上传为项目下的 `videos/input.mp4`。首次建议用一段能清楚看到路口灯头的短片。保持当前目录为项目根目录，执行：

```bash
.runtime/venv/bin/python track_traffic_lights.py \
  videos/input.mp4 output/traffic_lights.mp4 \
  --checkpoint weights/sam3.pt
```

成功后，终端会打印结果路径、输出编码和有检测结果的帧数。打开 `output/traffic_lights.mp4`，检查灯头周围的黄色框、`ID` 标签，以及同一盏灯在连续帧中的 ID 是否一致。再次运行时请换一个输出文件名，脚本会拒绝覆盖已有文件。

如果沿用已经配好的服务器环境，可在该环境里运行 `python -m pip install --only-binary=av 'av>=16'` 补装视频编码依赖。用 `setup.sh` 安装的环境会自动安装 PyAV。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| CUDA 检查失败 | 先确认 `nvidia-smi` 能看到 GPU，且驱动支持 CUDA 12.8。容器或调度任务也需要分配 GPU。 |
| 下载返回 401 或 403 | 检查 Hugging Face 网页上是否已获得模型访问权限，以及 CLI 登录的账号是否一致。 |
| 权重文件不存在 | 从项目根目录运行命令，确认 `weights/sam3.pt` 已完整下载。 |
| 内存或显存不足 | 先截取几秒的输入视频，验证流程后再处理更长的片段。 |
| 导出的视频没有框 | 查看终端报告的检测帧数，并用灯头清晰、占画面较大的片段复测。 |
