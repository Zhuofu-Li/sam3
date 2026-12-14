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

### CPU Decord 视频解码

`propagate_cam_masks.py` 默认使用 `--decoder decord-cpu`，每个工作进程使用 2 个视频解码线程，SAM3 仍在 GPU 推理。新环境的 `setup.sh` 会安装 CPU 版 Decord。已有项目环境只需在项目根目录运行一次以下命令，使用预编译包，无需运行 `setup_decord_gpu.sh`。

```bash
mkdir -p .tmp .cache/pip
TMPDIR="$PWD/.tmp" PIP_CACHE_DIR="$PWD/.cache/pip" .runtime/venv/bin/python -m pip install --only-binary=:all: --no-deps --force-reinstall decord==0.6.0
```

`--decode-threads 1` 可降低每个进程的解码线程数。此选项不限制 PyTorch 等其他线程。每次推理顺序解码一次，在 SAM3 加载视频时缓存原分辨率的提示框及其上下文。上游进度条可能仍显示 OpenCV，请以工作进程打印的 Decord 设备信息为准。开启预览时额外缓存输出区间的原始整帧（1280×720 的 900 帧约 2.32 GiB），批量运行推荐 `--no-preview`。独立检测、检查和离线预览工具的读取方式保持不变。

保留 `--decoder opencv` 作为对照。`--decoder decord-gpu` 仅适用于已单独安装 CUDA 版 Decord 的环境。CPU 版直接使用 [PyPI 预编译包](https://pypi.org/project/decord/0.6.0/)，不要求安装 FFmpeg 开发库。

`--count 32` 表示目标为 32 条成功结果。多卡运行时，每张卡加载一次模型，空闲后领取下一条任务。指定 `--sample-id` 时只处理该样本。

两个 Decord 模式允许视频总帧数与索引相差最多 4 帧（含 4 帧）。按 Decord 报告并完整读出的帧数确定视频长度，仍遵守 `--start` 和 `--frames`。默认假设差异在片尾，已有框沿用原帧号。视频较短时丢弃越界框，较长时新增帧按现有外推规则处理。中途丢帧可能使后续框错位。可在 `timing.json` 中核对 `indexed_frames` 和 `decoded_frames`。

相差超过 4 帧、解码提前结束、调整后输出区间为空或所有框均越界时，跳过该样本并按索引顺序补位。其他异常仍会中止对应工作进程。

跳过的样本目录只含 `skipped.json`。整批报告 `benchmark.json` 用 `requested`、`completed` 记录目标数和成功数，`samples` 列出成功结果，`skipped` 汇总跳过原因。吞吐按成功样本和整批耗时计算。候选用完仍未达标时，程序保留已有结果，写完报告后提示缺口并返回非零退出码。含跳过样本的报告不参与加速比或解码器对比。

在相同 GPU 上依次跑两次，使用同一份索引和权重。默认为项目权重，也可以给两条命令同时指定 `--checkpoint`。

```bash
PY=.runtime/venv/bin/python
OUT=output/decoder_$(date +%Y%m%d_%H%M%S)
for D in opencv decord-cpu; do
  "$PY" propagate_cam_masks.py "$OUT/$D" --decoder "$D" --gpus 0 --no-preview \
    --sample-id DI20251209080257D2919915792 || break
done
"$PY" compare_decoders.py "$OUT/opencv" "$OUT/decord-cpu"
```

比较整次运行时间，包含视频加载。单独的跟踪耗时不含初次会话加载。比较工具按 ID 和原始帧号统计像素 IoU，排除两边都为空的帧。它衡量两组输出的一致性，真实精度需结合标注或人工检查。

### 快速试跑

服务器完成环境和权重配置后，在仓库根目录运行 `git pull --ff-only && ./quick.sh`。脚本使用 GPU 0 至 4 试跑 5 条视频，在 `output/chunk_masks_日期_时间/<样本ID>/` 生成分段掩码和 `preview.mp4`。默认使用项目配置的索引，可通过 `SAM3_INDEX=/path/to/chunks.json ./quick.sh` 指定新索引。

### 用清晰框播种并检查传播漂移

`propagate_cam_masks.py` 同时支持 1.1 的 samples 和 1.2 的 chunks。新版按 sample_id、camera、instance_id 合并片段，原帧号为半开区间 range 的起点加 chunk 内下标。重叠帧优先选有效框，再选较高 scores，同分优先较小 chunk_index。输入框按原图像素 XYXY 读取。以下命令从原视频第 0 帧开始处理最多 250 帧：

```bash
.runtime/venv/bin/python propagate_cam_masks.py "$INDEX" output/demo/run01 \
  --checkpoint "$CKPT" --count 3 --frames 250
```

每条实例优先在输出窗口内按框面积与局部清晰度选择种子。窗口内缺少合格种子时，从窗口外按距离寻找。传播覆盖指定窗口，默认从第 0 帧到视频结束，可用 `--start` 和 `--frames` 缩短。首末有效框之外的非空结果标为 `extrapolated`，空预测标为 `not_visible`；这两类帧均缺少检测框核验。有框帧上，预测 mask 外接框与检测框的 IoU 低于 `--iou`（默认 0.40）就尝试重新分割。初始种子和重分割结果的外接框 IoU 也需达到该阈值。CSV 中的 chunk_id、boxes_index 和 detector_score 可追溯提示来源。

相对路径 `boxes_path` 从 `roots.frame_data` 解析，`video_path` 从 `roots.video` 解析。绝对路径直接使用。根目录缺省或为相对路径时，以索引文件所在目录为基准。NPZ 的 `boxes` 为原图像素 XYXY，形状为 `(num_frames, 4)`，可选的 `scores`、`valid` 为一维同长度数组。非有限坐标、空框和无效行按缺框处理。旧索引仍可内嵌 `boxes`、`scores`。

默认每个 chunk 保存为 `<样本ID>/<chunk_id>.npz`。同一实例连续跟踪后按半开区间切分，重叠帧写入各自的文件。例如 `[186, 279)` 覆盖原视频第 186 至 278 帧，共 93 帧。指定输出窗口或视频较短时只保存交集，跳过没有交集的片段。旧版 `samples` 索引仍输出 `<样本ID>/<ID>/housing.npz`。每个样本另存 `frames.csv` 和无声双栏 `preview.mp4`。可用 `--mask-format png` 保存逐帧 PNG，或用 `--no-preview` 跳过预览。

默认从 RF-DETR 首末有效框向两侧各额外传播最多 3 秒（25 FPS 时每侧最多 75 帧），不超出视频或指定输出区间。在有效框范围外，某个方向连续 5 帧掩码为空或运动、面积异常时，该方向停止。可信帧会重置连续异常计数。可用 `--max-extrapolation-seconds` 手动设置每侧秒数，设为 `0` 可关闭额外传播。

### 三卡对比 30 个完整视频

默认逐 ID 串行传播。`--joint-propagation` 让同一视频中同时活跃的 ID 共享传播流。两个方向分别从各自种子起步，在目标加入、退出和纠偏时重新打开传播流。纠偏只更新对应 ID，每个 ID 独立执行边界和连续异常检查。联合模式保留其他目标的跟踪状态，显存占用和掩码结果可能与串行不同。两种模式都将视频轮流分给各张卡，每卡只加载一次模型。

在项目根目录依次运行，等第一条完成再启动第二条。下面使用脚本默认索引和项目权重，可按需给两次运行传入相同的 `--checkpoint`。重复实验时换一组新目录。

```bash
.runtime/venv/bin/python propagate_cam_masks.py output/bench30/serial --gpus 0 1 2 --count 30 --no-preview
.runtime/venv/bin/python propagate_cam_masks.py output/bench30/joint --gpus 0 1 2 --count 30 --no-preview --joint-propagation --compare-with output/bench30/serial/benchmark.json
```

两次都保存 NPZ、CSV 和每个样本的 `timing.json`。`--no-preview` 跳过视频编码。终端和输出根目录的 `benchmark.json` 会报告整批实际耗时、吞吐、累计跟踪时间、非空目标帧及纠偏次数。联合模式按视频统计共享跟踪耗时，逐 ID 报告帧数和纠偏耗时。比较时会核对样本顺序、ID、帧范围、GPU 分配、路径及主要参数。加速比等于串行整批实际秒数除以联合整批实际秒数，大于 1 表示联合更快。多卡累计跟踪耗时有重叠。非空帧数相同也不保证掩码相同。

可运行 `python -m unittest test_joint_propagation`，使用模拟跟踪器验证调度和输出。

NPZ 按原视频帧号保存紧凑的二值区域，空帧恢复为全黑。读取一次后可反复按原视频零基帧号访问：

```python
from mask_archive import MaskArchive

masks = MaskArchive("output/demo/run01/<样本ID>/<chunk_id>.npz")
mask = masks[masks.first_frame]  # 原分辨率 H×W 的 bool 数组
mask_255 = mask.astype("uint8") * 255
```

终端计时中的重分割时间已包含在跟踪时间内。掩码处理时间包含裁剪、位打包和保存。预览直接使用内存中的紧凑掩码。

| 现象 | 处理 |
| --- | --- |
| CUDA 检查失败 | 先确认 `nvidia-smi` 能看到 GPU，且驱动支持 CUDA 12.8。容器或调度任务也需要分配 GPU。 |
| 下载返回 401 或 403 | 检查 Hugging Face 网页上是否已获得模型访问权限，以及 CLI 登录的账号是否一致。 |
| 权重文件不存在 | 从项目根目录运行命令，确认 `weights/sam3.pt` 已完整下载。 |
| 内存或显存不足 | 先截取几秒的输入视频，验证流程后再处理更长的片段。 |
| 导出的视频没有框 | 查看终端报告的检测帧数，并用灯头清晰、占画面较大的片段复测。 |
