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

## 检查 RF-DETR 索引的帧对齐与逐帧掩码

在项目根目录使用完整 JSON 索引。默认选择第一条有有效交通灯框的 `cam_1` 样本，也可用 `--sample-id` 指定。索引中的 MP4 路径在本机不可用时，用 `--video /path/to/input.mp4` 指向同一视频。

```bash
.runtime/venv/bin/python inspect_cam_masks.py /path/to/index.json output/inspect_01 \
  --sample-id DI20251209080102D2924087254 --checkpoint weights/sam3.pt
```

按原图像素 XYXY 解读检测框。每帧每个有效框独立提示 SAM 3 实例分割，保留框内的整盏信号灯预测。每个 ID 在 `<id>/housing/` 下保存一套原分辨率二值 PNG，文件名是从 0 开始的原视频帧号。`null` 和区间外帧写全黑，具体原因见 `frames.csv`。

查看 `preview.mp4` 中的黄框、青色整灯 mask，以及帧号、ID 和框数组下标 i。默认按长度推断布局：数组长度等于视频帧数时按整段视频索引，否则若匹配 range 的闭区间或半开区间长度则从 range 起点映射；其余情况要求显式选择。可用 `--layout video` 或 `--layout range` 指定起点，再用 `--frame-offset -1` 等参数调整。重跑请换输出目录，方便比较。每个 ID 每帧生成一张图片，请按视频长度及 ID 数量预留空间。

## 常见问题

### 用清晰框播种并检查传播漂移

`propagate_cam_masks.py` 同时支持 1.1 的 samples 和 1.2 的 chunks。新版按 sample_id、camera、instance_id 合并片段，原帧号为半开区间 range 的起点加 chunk 内下标。重叠帧优先选有效框，再选较高 scores，同分优先较小 chunk_index。输入框按原图像素 XYXY 读取。以下命令从原视频第 0 帧开始处理最多 250 帧：

```bash
.runtime/venv/bin/python propagate_cam_masks.py "$INDEX" output/demo/run01 \
  --checkpoint "$CKPT" --count 3 --frames 250
```

每条实例优先在输出窗口内按框面积与局部清晰度选择种子。窗口内缺少合格种子时，从窗口外按距离寻找。传播覆盖指定窗口，默认从第 0 帧到视频结束，可用 `--start` 和 `--frames` 缩短。首末有效框之外的非空结果标为 `extrapolated`，空预测标为 `not_visible`；这两类帧均缺少检测框核验。有框帧上，预测 mask 外接框与检测框的 IoU 低于 `--iou`（默认 0.35）就尝试重新分割。CSV 中的 chunk_id、boxes_index 和 detector_score 可追溯提示来源。

每个样本默认生成每个 ID 的整灯二值掩码 `<ID>/housing.npz`、`frames.csv` 和无声双栏 `preview.mp4`。设置 `SAM3_INDEX` 后可省略索引位置参数。使用 `--mask-format png` 可恢复逐帧 PNG；批处理时加 `--no-preview` 跳过预览。首末有效框外默认每侧最多传播 1 秒，连续 5 帧不可信时提前停止。

NPZ 按原视频帧号保存紧凑的二值区域，空帧恢复为全黑。读取一次后可反复按原视频零基帧号访问：

```python
from mask_archive import MaskArchive

masks = MaskArchive("output/demo/run01/<样本ID>/<目标ID>/housing.npz")
mask = masks[masks.first_frame]  # 原分辨率 H×W 的 bool 数组
mask_255 = mask.astype("uint8") * 255
```

终端计时中的重分割时间已包含在跟踪时间内。掩码处理时间包含裁剪、位打包和保存。预览直接使用内存中的紧凑掩码。

### 可选的 SAM3 红绿灯补测

默认关闭。在已选中的视频窗口内，从起始帧开始每 10 帧用 `traffic light` 做一次全图检测。三卡各跑一个样本的前 250 帧可用以下命令。权重默认位于 `weights/sam3.pt`，也可以传入 `--checkpoint`。

```bash
.runtime/venv/bin/python propagate_cam_masks.py "output/demo/$(date +%Y%m%d_%H%M%S)" \
  --gpus 0 1 2 --count 3 --frames 250 --supplement --supplement-interval 10
```

候选必须在三个连续采样点中至少出现两次。若同帧匹配已有检测框或传播掩码外接框，整条候选轨迹会被过滤。通过种子分割检查后才分配新 ID，沿用双向传播和纠偏。短暂出现、移动过快或紧邻其他灯的目标可能漏掉。补测不会搜索索引之外的视频。

预览左栏仅在有检测框时画框，右栏显示逐帧掩码。绿色表示 RF-DETR，橙色表示 SAM3 新增。可通过 `frames.csv` 的 `source` 列区分 `rfdetr` 和 `sam3`。补测结果写入每个样本的 `supplement.json`，终端最后汇总各样本新增 ID、检测去重时间、候选验证和新增轨迹处理时间。累计用时包含并行重叠部分，新增轨迹耗时已计入 ID 总计。

| 现象 | 处理 |
| --- | --- |
| CUDA 检查失败 | 先确认 `nvidia-smi` 能看到 GPU，且驱动支持 CUDA 12.8。容器或调度任务也需要分配 GPU。 |
| 下载返回 401 或 403 | 检查 Hugging Face 网页上是否已获得模型访问权限，以及 CLI 登录的账号是否一致。 |
| 权重文件不存在 | 从项目根目录运行命令，确认 `weights/sam3.pt` 已完整下载。 |
| 内存或显存不足 | 先截取几秒的输入视频，验证流程后再处理更长的片段。 |
| 导出的视频没有框 | 查看终端报告的检测帧数，并用灯头清晰、占画面较大的片段复测。 |
