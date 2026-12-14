"""Render previews from saved masks and original videos without running SAM 3."""

import argparse
import ast
import csv
import json
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from mask_archive import MaskArchive
from propagate_cam_masks import index_root, mask_rect, render_preview


def read_mask_entry(folder, frame, archive):
    if archive is not None:
        index = frame - archive.first_frame
        if not 0 <= index < len(archive):
            raise ValueError(f"Frame {frame} is outside the saved mask range for {folder.name}")
        start, stop = archive.offsets[index:index + 2]
        if start == stop:
            return None, None
        return tuple(map(int, archive.rects[index])), archive.bits[start:stop]

    path = folder / "housing" / f"{frame:06d}.png"
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved mask: {path}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read saved mask: {path}")
    x, y, right, bottom = mask_rect(mask)
    if right <= x or bottom <= y:
        return None, None
    return (x, y, right, bottom), np.packbits(mask[y:bottom, x:right] != 0)


def read_records(sample):
    records = defaultdict(list)
    archives = {}
    chunk_files = {path.stem: path for path in sample.glob("*.npz")}
    timing = sample / "timing.json"
    metadata = json.loads(timing.read_text(encoding="utf8")) if timing.exists() else {}
    with (sample / "frames.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        required = {"frame", "id", "boxes_index", "status", "detector_xyxy"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError("frames.csv must come from propagate_cam_masks.py")

        for row in rows:
            frame, obj = int(row["frame"]), int(row["id"])
            folder = sample / str(obj)
            if chunk_files:
                chunk = row["chunk_id"]
                if not chunk:
                    records[frame].append((obj, "-", None, "outside", None, None))
                    continue
                if chunk not in chunk_files:
                    raise FileNotFoundError(f"Missing chunk mask {chunk} in {sample}")
                if chunk not in archives:
                    archives[chunk] = MaskArchive(chunk_files[chunk])
                archive = archives[chunk]
            else:
                chunk = row.get("chunk_id")
                if chunk and "output_first" in metadata:
                    if Path(chunk).name != chunk or chunk in (".", ".."):
                        raise ValueError(f"Invalid chunk ID: {chunk}")
                    folder = sample / chunk
                path = folder / "housing.npz"
                if obj not in archives:
                    archives[obj] = MaskArchive(path) if path.is_file() else None
                archive = archives[obj]
            rect, packed = read_mask_entry(folder, frame, archive)
            box = ast.literal_eval(row["detector_xyxy"]) if row["detector_xyxy"] else None
            records[frame].append((obj, row["boxes_index"], box, row["status"], rect, packed))

    if not records:
        raise ValueError("frames.csv has no saved frames")
    first, stop = min(records), max(records) + 1
    if "output_first" in metadata:
        first, stop = metadata["output_first"], metadata["output_stop"]
        for frame in range(first, stop):
            records.setdefault(frame, [])
    if first < 0 or len(records) != stop - first:
        raise ValueError("frames.csv must cover a contiguous range of source frames")
    return records, first, stop


def render_sample(video, sample, expected_window=None):
    output = sample / "preview.mp4"
    if not video.is_file():
        raise FileNotFoundError(f"Original video not found: {video}")
    if output.exists():
        raise FileExistsError(f"Preview already exists: {output}")
    records, first, stop = read_records(sample)
    if expected_window is not None and (first, stop) != expected_window:
        raise ValueError(f"Saved frame range [{first}, {stop}) differs from benchmark.json")
    codec = render_preview(video, sample, records, first, stop)
    print(f"Saved {output} (source frames {first}–{stop - 1}, {codec})", flush=True)


@cache
def video_paths(index_path):
    index = json.loads(index_path.read_text(encoding="utf-8-sig"))
    if "chunks" in index:
        video_root = index_root(index, index_path.parent, "video")
        return {chunk["sample_id"]: video_root / chunk["video_path"]
                for chunk in index["chunks"]
                if chunk["camera"] == "cam_1" and chunk["label"] == "traffic light"}
    return {sample["sample_id"]: index_path.parent / sample["cameras"]["cam_1"]["video_path"]
            for sample in index["samples"] if "cam_1" in sample["cameras"]}


def render_batch(runs):
    saved = skipped = failed = 0
    for run in runs:
        try:
            report = json.loads((run / "benchmark.json").read_text(encoding="utf-8-sig"))
            samples = report["config"]["videos"]
            videos = video_paths(Path(report["config"]["index"]).resolve())
        except (KeyError, OSError, ValueError) as error:
            print(f"{run}: {error}", file=sys.stderr, flush=True)
            failed += 1
            continue
        for name, first, stop, _ in samples:
            if name in report.get("skipped", {}):
                print(f"Skipped unavailable sample {name}", flush=True)
                skipped += 1
                continue
            if Path(name).name != name or name in ("", ".", ".."):
                print(f"{run}: invalid sample name {name!r}", file=sys.stderr, flush=True)
                failed += 1
                continue
            sample = run / name
            if (sample / "preview.mp4").exists():
                print(f"Skipped existing {sample / 'preview.mp4'}", flush=True)
                skipped += 1
                continue
            try:
                render_sample(videos[name], sample, (first, stop))
            except (KeyError, OSError, RuntimeError, SyntaxError, ValueError) as error:
                print(f"{sample}: {error}", file=sys.stderr, flush=True)
                failed += 1
            else:
                saved += 1
    print(f"Preview batch complete: {saved} saved, {skipped} skipped, {failed} failed")
    return int(failed > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, help="Original MP4 used for propagation")
    parser.add_argument("sample", nargs="?", type=Path, help="Sample output directory containing frames.csv and ID folders")
    parser.add_argument("--batch", nargs="+", type=Path, metavar="RUN_DIR",
                        help="Render all samples from each run directory's benchmark.json")
    args = parser.parse_args()
    if args.batch:
        if args.video is not None or args.sample is not None:
            parser.error("--batch cannot be combined with video or sample")
        raise SystemExit(render_batch(args.batch))
    if args.video is None or args.sample is None:
        parser.error("Specify video and sample, or pass --batch RUN_DIR")
    try:
        render_sample(args.video, args.sample)
    except (OSError, RuntimeError, SyntaxError, ValueError) as error:
        parser.exit(1, f"Could not render preview: {error}\n")


if __name__ == "__main__":
    main()
