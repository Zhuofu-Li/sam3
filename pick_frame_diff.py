"""Pick five cam_1 traffic-light videos with a nonzero frame difference within tolerance."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from decord_input import FRAME_TOLERANCE, open_cpu_reader
from inspect_cam_masks import frame_origin
from propagate_cam_masks import DEFAULT_INDEX, eligible_samples, index_root, index_samples


def check_video(path, indexed):
    reader = open_cpu_reader(path, 2)
    count = len(reader)
    if count <= 0 or not 0 < abs(count - indexed) <= FRAME_TOLERANCE:
        return None
    # Only scan matching videos to catch an early EOF before starting SAM3.
    for _ in range(count):
        reader.next()
    return count


def has_visible_box(tracks, indexed, count):
    for track in tracks:
        origin = frame_origin(track, indexed, "auto", 0)
        if any(box is not None and 0 <= origin+i < min(count, indexed)
               for i, box in enumerate(track["boxes"])):
            return True
    return False


def pick(args, index):
    from decord._ffi.base import DECORDError, DECORDLimitReachedError

    chosen = {}
    paths = set()
    samples = index_samples(index, index_dir=args.index.parent)
    for name, cam, tracks, _, _ in eligible_samples(args, samples, args.gpus):
        path = (args.index.parent / cam["video_path"]).resolve()
        if path in paths:
            continue
        indexed = cam["frames"]
        try:
            count = check_video(path, indexed)
        except (DECORDError, DECORDLimitReachedError, OSError, RuntimeError, ValueError, StopIteration) as exc:
            print(f"跳过 {name}，读取失败 {exc!r}", file=sys.stderr, flush=True)
            continue
        if count is None or not has_visible_box(tracks, indexed, count):
            continue
        paths.add(path)
        chosen[name] = (indexed, count, count-indexed, str(path))
        print(f"[{len(chosen)}/5] {name}  索引 {indexed}  解码 {count}  差 {count-indexed:+d}", flush=True)
        if len(chosen) == 5:
            break
    return chosen


def subset(index, chosen, index_dir):
    # Preserve original chunk provenance and resolve paths relative to the source index.
    if "chunks" in index:
        frame_root = index_root(index, index_dir, "frame_data")
        chunks = [dict(c, video_path=chosen[c["sample_id"]][-1]) for c in index["chunks"]
                  if c["sample_id"] in chosen and c["camera"] == "cam_1" and c["label"] == "traffic light"]
        for chunk in chunks:
            if "boxes_path" in chunk:
                chunk["boxes_path"] = str(frame_root / chunk["boxes_path"])
        return {"chunks": chunks}
    samples = []
    for sample in index["samples"]:
        name = sample["sample_id"]
        if name in chosen:
            cam = dict(sample["cameras"]["cam_1"], video_path=chosen[name][-1])
            samples.append(dict(sample_id=name, cameras={"cam_1": cam}))
    return {"samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the subset and results")
    parser.add_argument("--index", type=Path, default=os.environ.get("SAM3_INDEX") or DEFAULT_INDEX)
    parser.add_argument("--run", action="store_true", help="Run joint SAM3 segmentation with previews")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/sam3.pt"))
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.set_defaults(sample_id=None, layout="auto", frame_offset=0, start=0, frames=None)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    with args.index.open(encoding="utf-8-sig") as file:
        index = json.load(file)
    chosen = pick(args, index)
    if not chosen:
        raise SystemExit(f"未找到帧数相差 1 至 {FRAME_TOLERANCE} 帧的可用视频")
    args.output.mkdir(parents=True)
    selected = args.output / "selected.json"
    selected.write_text(json.dumps(subset(index, chosen, args.index.parent), ensure_ascii=False), encoding="utf8")
    with (args.output / "videos.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "indexed_frames", "decoded_frames", "difference", "video_path"])
        for name, info in chosen.items():
            writer.writerow([name, *info])
    del index
    command = [sys.executable, str(Path(__file__).with_name("propagate_cam_masks.py")),
               str(selected), str(args.output / "results"), "--checkpoint", str(args.checkpoint),
               "--count", str(len(chosen)), "--joint-propagation",
               "--gpus", *map(str, args.gpus)]
    print(shlex.join(command), flush=True)
    if len(chosen) < 5:
        raise SystemExit(f"只找到 {len(chosen)}/5 条，已保存清单，可用上方命令单独试跑。")
    if args.run:
        raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
