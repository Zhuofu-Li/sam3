"""Inspect one cam_1 sample using RF-DETR pixel XYXY boxes and SAM 3 instance masks."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from track_traffic_lights import write_video


def select_camera(index, sample_id):
    for sample in index["samples"]:
        if sample_id is not None and sample["sample_id"] != sample_id:
            continue
        camera = sample["cameras"].get("cam_1")
        if camera:
            tracks = [t for t in camera.get("annotations", {}).get("rfdetr", [])
                      if t.get("label") == "traffic light"]
            if any(any(b is not None for b in t["boxes"]) for t in tracks):
                return sample["sample_id"], camera, tracks
    raise ValueError("No matching cam_1 sample with a non-null traffic light box")


def frame_origin(track, frames, layout, offset):
    """Map original array index i to zero-based video frame origin + i."""
    n = len(track["boxes"])
    if layout == "video" or (layout == "auto" and n == frames):
        return offset
    start, end = track["range"]
    if layout == "range" or n in (end - start, end - start + 1):
        return start + offset
    raise ValueError(f"ID {track['id']}: {n} boxes, range {start,end}, {frames} frames. "
                     "Inspect the index and specify --layout video or range.")


def pixel_box(raw, w, h):
    x1, y1, x2, y2 = map(float, raw)
    if not all(map(math.isfinite, (x1, y1, x2, y2))):
        raise ValueError(f"Non-finite box: {raw}")
    box = max(0, math.floor(x1)), max(0, math.floor(y1)), min(w, math.ceil(x2)), min(h, math.ceil(y2))
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"Empty pixel box after clipping: {raw}")
    return box


def make_segmenter(checkpoint):
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3 requires a CUDA GPU")
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), enable_inst_interactivity=True)
    processor = Sam3Processor(model)

    @torch.inference_mode()
    def segment(frame, box):
        x1, y1, x2, y2 = box
        pad = max(12, (max(x2 - x1, y2 - y1) + 1) // 2)
        left, top = max(0, x1 - pad), max(0, y1 - pad)
        crop = frame[top:y2 + pad, left:x2 + pad]
        prompt = np.array([x1-left, y1-top, x2-left, y2-top], dtype=np.float32)
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            state = processor.set_image(image)
            masks, _, _ = model.predict_inst(state, box=prompt, multimask_output=False)
        return masks[0, y1-top:y2-top, x1-left:x2-left].astype(bool)

    return segment


def emission_mask(bgr, housing):
    """Keep colored bright components and adjoining bright low-saturation cores."""
    hue, sat, val = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    color = (hue <= 95) | (hue >= 165)
    seed = housing & color & (sat >= 75) & (val >= 125)
    candidate = seed | (housing & (sat < 75) & (val >= 210))
    _, labels = cv2.connectedComponents(candidate.astype(np.uint8))
    return np.isin(labels, np.unique(labels[seed]))


def process(video, dest, camera, tracks, origins, segment):
    cap = cv2.VideoCapture(str(video))
    width, height = camera["width"], camera["height"]
    count = 0
    for track in tracks:
        for kind in ("housing", "emission"):
            (dest / str(track["id"]) / kind).mkdir(parents=True)

    try:
        with (dest / "frames.csv").open("w", newline="", encoding="utf8") as log:
            rows = csv.writer(log)
            rows.writerow(["frame", "id", "box_index", "status", "x1", "y1", "x2", "y2",
                           "housing_pixels", "emission_pixels"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise ValueError("Decoded size differs from the index; check box coordinate space")
                for track, origin in zip(tracks, origins, strict=True):
                    i = count - origin
                    boxes = track["boxes"]
                    inside = 0 <= i < len(boxes)
                    raw = boxes[i] if inside else None
                    status = "null" if inside else "outside"
                    masks = np.zeros((2, height, width), dtype=np.uint8)
                    box = ("",) * 4
                    if raw is not None:
                        box = pixel_box(raw, width, height)
                        x1, y1, x2, y2 = box
                        housing = segment(frame, box)
                        light = emission_mask(frame[y1:y2, x1:x2], housing)
                        masks[0, y1:y2, x1:x2] = housing * 255
                        masks[1, y1:y2, x1:x2] = light * 255
                        status = "box"
                    for kind, mask in zip(("housing", "emission"), masks, strict=True):
                        path = dest / str(track["id"]) / kind / f"{count:06d}.png"
                        if not cv2.imwrite(str(path), mask):
                            raise OSError(f"Could not write {path}")
                    rows.writerow([count, track["id"], i if inside else "", status, *box,
                                   np.count_nonzero(masks[0]), np.count_nonzero(masks[1])])
                count += 1
    finally:
        cap.release()
    if count != camera["frames"] or count == 0:
        raise ValueError(f"Decoded {count} frames; index declares {camera['frames']}")

    def overlay(f, frame):
        cv2.putText(frame, f"frame {f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        for track, origin in zip(tracks, origins, strict=True):
            i = f - origin
            boxes = track["boxes"]
            if not 0 <= i < len(boxes) or boxes[i] is None:
                continue
            x1, y1, x2, y2 = pixel_box(boxes[i], width, height)
            for kind, color in (("housing", (255, 180, 0)), ("emission", (220, 0, 255))):
                path = dest / str(track["id"]) / kind / f"{f:06d}.png"
                mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0
                frame[mask] = .5 * frame[mask] + .5 * np.asarray(color)
            cv2.rectangle(frame, (x1,y1), (x2-1,y2-1), (0, 230, 255), 1)
            cv2.putText(frame, f"ID {track['id']} i={i}", (x1, max(14,y1-3)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 230, 255), 1, cv2.LINE_AA)

    return write_video(video, dest / "preview.mp4", {}, overlay=overlay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path, help="New directory for this inspection")
    parser.add_argument("--sample-id", help="Default: first eligible cam_1 sample")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/sam3.pt"))
    parser.add_argument("--video", type=Path, help="Override selected camera's video_path")
    parser.add_argument("--layout", choices=["auto", "video", "range"], default="auto")
    parser.add_argument("--frame-offset", type=int, default=0,
                        help="Add to mapped frame, e.g. -1 for a one-based range start")
    args = parser.parse_args()
    with args.index.open(encoding="utf-8-sig") as file:
        sample, camera, tracks = select_camera(json.load(file), args.sample_id)
    video = args.video or Path(camera["video_path"])
    if not video.is_absolute() and args.video is None:
        video = args.index.parent / video
    if not video.is_file() or not args.checkpoint.is_file():
        parser.error(f"Check video and checkpoint paths: {video}, {args.checkpoint}")
    if args.output.exists():
        parser.error("Choose a new output directory")
    ids = [t["id"] for t in tracks]
    if any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        parser.error("Expected unique integer RF-DETR IDs within this camera")
    origins = [frame_origin(t, camera["frames"], args.layout, args.frame_offset) for t in tracks]
    segment = make_segmenter(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp) / "result"
        print(f"Processing {sample} cam_1: {video}", flush=True)
        codec = process(video, dest, camera, tracks, origins, segment)
        info = dict(sample_id=sample, camera="cam_1", video=str(video), layout=args.layout,
                    frame_offset=args.frame_offset, origin_by_id=dict(zip(ids, origins)), codec=codec)
        (dest / "sample.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        dest.rename(args.output)
    print(f"Saved {args.output / 'preview.mp4'}")


if __name__ == "__main__":
    main()
