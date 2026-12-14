"""Propagate and correct cam_1 traffic-light masks from indexed RF-DETR boxes."""
import argparse
import csv
import json
import math
import multiprocessing
import os
from collections import deque
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from inspect_cam_masks import frame_origin, make_segmenter, pixel_box
from track_traffic_lights import write_video
from mask_archive import save_masks

DEFAULT_INDEX = (
    "/home/dataset/data/style_change/home/wlz/private_repro/lololololol/phase2/"
    "outputs/data_preprocess/detect/rfdetr_traffic_light_xxlarge_exp4/split_chunks/chunks.json"
)


def index_samples(index, sample_id=None):
    if "chunks" not in index:
        yield from index["samples"]
        return
    grouped = {}
    for chunk in index["chunks"]:
        name = chunk["sample_id"]
        if chunk["camera"] == "cam_1" and chunk["label"] == "traffic light":
            if sample_id is None or name == sample_id:
                grouped.setdefault(name, []).append(chunk)
    for name, chunks in grouped.items():
        head = chunks[0]
        count = head["video_frames"]
        tracks = {}
        for c in sorted(chunks, key=lambda c: (c["chunk_index"], c["chunk_id"])):
            if any(c[k] != head[k] for k in ("video_path","video_frames","width","height","fps")):
                raise ValueError(f"Inconsistent video metadata for {name}")
            begin, end = c["range"]
            boxes, scores = c["boxes"], c["scores"]
            if not (0 <= begin < end <= count and
                    end-begin == c["num_frames"] == len(boxes) == len(scores)):
                raise ValueError(f"Invalid half-open range or array lengths: {c['chunk_id']}")
            obj = c["instance_id"]
            if obj not in tracks:
                tracks[obj] = dict(id=obj, label="traffic light", boxes=[None]*count,
                                   range=[0,count], provenance={})
            track = tracks[obj]
            for i, (box, score) in enumerate(zip(boxes, scores, strict=True)):
                f = begin+i
                prior = track["provenance"].get(f)
                if prior is not None:
                    prior_score = prior[2]
                    old_rank = (track["boxes"][f] is not None, prior_score if prior_score is not None else -1)
                    new_rank = (box is not None, score if score is not None else -1)
                    if new_rank <= old_rank:
                        continue
                track["boxes"][f] = box
                track["provenance"][f] = (c["chunk_id"], i, score)
        cam = {k:head[k] for k in ("video_path","width","height","fps")}
        cam.update(frames=count, annotations={"rfdetr":list(tracks.values())})
        yield {"sample_id":name,"cameras":{"cam_1":cam}}


class Frames:
    def __init__(self, path, size):
        self.cap = cv2.VideoCapture(str(path))
        self.size = size
        self.next_index = 0

    def read(self, index):
        if self.next_index != index and not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f"Cannot seek to frame {index}")
        ok, image = self.cap.read()
        if not ok or image.shape[1::-1] != self.size:
            raise ValueError(f"Cannot decode frame {index} at indexed size {self.size}")
        self.next_index = index + 1
        return image

    def close(self):
        self.cap.release()


def mask_rect(mask):
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    return x, y, x+w, y+h


def box_iou(a, b):
    x, y, r, s = a
    l, t, u, v = b
    inter = max(0, min(r,u)-max(x,l)) * max(0, min(s,v)-max(y,t))
    return inter / max(1, (r-x)*(s-y)+(u-l)*(v-t)-inter)


def fresh_mask(image, box, segment):
    x, y, r, b = box
    mask = np.zeros(image.shape[:2], bool)
    mask[y:b, x:r] = segment(image, box)
    return mask


def seed_candidates(frames, boxes_by_id, first, stop):
    by_frame = {}
    scores = {obj: [] for obj in boxes_by_id}
    for obj, boxes in boxes_by_id.items():
        for f, box in boxes.items():
            if first <= f < stop:
                by_frame.setdefault(f, []).append((obj, box))
    for f in sorted(by_frame):
        image = frames.read(f)
        for obj, (x, y, r, b) in by_frame[f]:
            roi = image[y:b, x:r]
            sharpness = cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
            scores[obj].append((math.sqrt((r-x)*(b-y)) * math.log1p(float(sharpness)), f))
    return {obj: [f for _, f in sorted(values, reverse=True)] for obj, values in scores.items()}


def propagate(tracker, new_track, obj, seed_frame, seed, end, step, frames, boxes, segment, threshold, stats):
    """Restart from the corrected mask so subsequent predictions use that correction."""
    import torch

    cursor, anchor = seed_frame, seed
    while cursor != end:
        sid = new_track()
        tracker.handle_request(dict(type="add_mask", session_id=sid, frame_index=cursor,
                                    obj_id=obj, mask=torch.from_numpy(anchor)))
        stream = tracker.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
            start_frame_index=cursor, max_frame_num_to_track=abs(end-cursor)+1,
            propagation_direction="forward" if step == 1 else "backward",
            force_tracker_propagation=True))
        expected = cursor + step
        with closing(stream):
            for result in stream:
                f = int(result["frame_index"])
                if f == cursor:
                    continue
                if f != expected:
                    raise RuntimeError(f"Expected frame {expected}, got {f}")
                stats["frames"] += 1
                data = result["outputs"]
                ids = list(data["out_obj_ids"])
                mask = (np.asarray(data["out_binary_masks"][ids.index(obj)], dtype=bool)
                        if obj in ids else np.zeros_like(anchor))
                if mask.shape != anchor.shape:
                    raise ValueError(f"Unexpected tracker mask shape {mask.shape}")
                status, iou = "propagated", None
                if f in boxes:
                    iou = box_iou(mask_rect(mask), boxes[f])
                    if iou < threshold:
                        correction_start = perf_counter()
                        corrected = fresh_mask(frames.read(f), boxes[f], segment)
                        stats["corrections"] += 1
                        stats["correction_time"] += perf_counter() - correction_start
                        if box_iou(mask_rect(corrected), boxes[f]) >= threshold:
                            mask, status = corrected, "reseed"
                        else:
                            mask, status = np.zeros_like(anchor), "rejected"
                yield f, mask, status, iou
                if f == end:
                    return
                if status == "reseed":
                    cursor, anchor = f, mask
                    break
                expected += step
            else:
                raise RuntimeError(f"Tracker ended before frame {end}")


def follows_recent_motion(frame, box, history):
    """Reject abrupt jumps or size changes relative to the most recent accepted box."""
    previous_frame, previous_box = history[-1]
    width, height = previous_box[2] - previous_box[0], previous_box[3] - previous_box[1]
    area = (box[2] - box[0]) * (box[3] - box[1])
    if not 0.5 * width * height <= area <= 2 * width * height:
        return False

    center_x = (previous_box[0] + previous_box[2]) / 2
    center_y = (previous_box[1] + previous_box[3]) / 2
    gap = abs(frame - previous_frame)
    if len(history) == 2:
        earlier_frame, earlier_box = history[0]
        scale = gap / abs(previous_frame - earlier_frame)
        center_x += (center_x - (earlier_box[0] + earlier_box[2]) / 2) * scale
        center_y += (center_y - (earlier_box[1] + earlier_box[3]) / 2) * scale
    distance = math.hypot((box[0] + box[2]) / 2 - center_x, (box[1] + box[3]) / 2 - center_y)
    return distance <= max(4, 0.5 * math.hypot(width, height)) * math.sqrt(gap)


def check_extrapolation(results, seed_frame, seed, edge, edge_box, step, max_untrusted):
    history = deque([(seed_frame, mask_rect(seed))], maxlen=2)
    empty = np.zeros_like(seed)
    untrusted = 0
    for f, mask, status, iou in results:
        if (f - edge) * step <= 0:
            if abs(f - edge) <= 1:
                box = mask_rect(mask)
                if box[0] < box[2] and box[1] < box[3]:
                    history.append((f, box))
                elif f == edge:
                    history.append((f, edge_box))
            yield f, mask, status, iou
            continue

        box = mask_rect(mask)
        if box[0] < box[2] and box[1] < box[3] and follows_recent_motion(f, box, history):
            untrusted = 0
            history.append((f, box))
            yield f, mask, "extrapolated", iou
        else:
            untrusted += 1
            status = "not_visible" if box[0] == box[2] else "extrapolation_rejected"
            yield f, empty, status, iou
            if untrusted >= max_untrusted:
                return


def refine_small_mask(frames, segment, f, mask, rect, detector, history, args):
    """Refine only the output. Never feed a speculative mask back to the tracker."""
    x, y, r, b = rect
    short = min(r-x, b-y)
    if not 0 < short < args.roi_short_side or f % args.roi_interval:
        return mask, ""
    if detector is not None:
        prompt = detector
    else:
        # Give the image model room to recover missing boundary pixels.
        h, w = mask.shape
        pad = max(1, round(short * .15))
        prompt = max(0,x-pad), max(0,y-pad), min(w,r+pad), min(h,b+pad)
    candidate = fresh_mask(frames.read(f), prompt, segment)
    new = mask_rect(candidate)
    if new == (0, 0, 0, 0):
        return mask, "empty"
    if detector is not None and box_iou(new, detector) < args.iou:
        return mask, "box"
    if history and not follows_recent_motion(f, new, history):
        return mask, "motion"
    # Compare actual foreground pixels, including disconnected regions.
    a, c, u, v = new
    region = np.s_[min(c,y):max(v,b), min(a,x):max(u,r)]
    old, refined = mask[region], candidate[region]
    n, m = np.count_nonzero(old), np.count_nonzero(refined)
    overlap = np.count_nonzero(old & refined)
    if not .5*n <= m <= 2*n or overlap < .4*(n+m-overlap):
        return mask, "overlap"
    if n == m == overlap:
        return mask, "unchanged"
    return candidate, "accepted"


def save_frame(dest, obj, f, mask):
    path = dest / str(obj) / "housing" / f"{f:06d}.png"
    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise OSError(f"Cannot write {path}")


def render_preview(video, dest, records, first, stop):
    def fit(image, w, h):
        ratio = min(w/image.shape[1], h/image.shape[0])
        scaled = cv2.resize(image, (max(1,round(image.shape[1]*ratio)), max(1,round(image.shape[0]*ratio))))
        panel = np.zeros((h,w,3), np.uint8)
        panel[:scaled.shape[0], :scaled.shape[1]] = scaled
        return panel

    def overlay(f, image):
        h,w = image.shape[:2]
        full, housing = image.copy(), image.copy()
        rects, labels = [], []
        for obj, i, box, status, rect, packed in records[f]:
            label = f"ID {obj} i={i} {status}"
            if box:
                x,y,r,b = box
                cv2.rectangle(full,(x,y),(r-1,b-1),(0,230,255),2)
                cv2.putText(full,str(obj),(x,max(14,y-2)),0,.55,(0,230,255),1)
                rects.append(box)
            if status == "outside":
                continue
            labels.append(label)
            if rect:
                x,y,r,b = rect
                mask = np.unpackbits(packed, count=(b-y)*(r-x)).reshape(b-y,r-x).view(bool)
                rects.append(rect)
                region = housing[y:b,x:r]
                region[mask] = .35 * region[mask] + .65 * np.asarray((255, 190, 0))
        if rects:
            x = max(0,min(q[0] for q in rects)-20)
            y = max(0,min(q[1] for q in rects)-20)
            r = min(w,max(q[2] for q in rects)+20)
            b = min(h,max(q[3] for q in rects)+20)
            housing = housing[y:b,x:r]
        pw = w//2
        for k,(canvas,title) in enumerate(((full,"RF-DETR"),(housing,"Housing"))):
            left,right = k*pw, pw if k == 0 else w
            image[:,left:right] = fit(canvas,right-left,h)
            cv2.putText(image,f"{title}  f={f}",(left+3,18),0,.49,(255,255,255),1,cv2.LINE_AA)
        for j,label in enumerate(labels):
            cv2.putText(image,label,(3,h-6-16*j),0,.43,(255,255,255),1,cv2.LINE_AA)
    return write_video(video,dest/"preview.mp4",{},overlay=overlay,frame_range=(first,stop))


def run_sample(video, dest, cam, tracks, first, stop, args, segment, tracker, *, timings=None):
    if timings is None:
        timings = {}
    id_seconds = {}
    timings["ids"] = id_seconds
    w,h = cam["width"],cam["height"]
    fps = float(cam["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Indexed FPS must be positive to calculate extrapolation length")
    max_extra = (cam["frames"] if args.max_extrapolation_seconds is None
                 else math.floor(args.max_extrapolation_seconds * fps))
    records = {f: [] for f in range(first,stop)}
    save_png = args.mask_format == "png"
    timings["format"] = args.mask_format.upper()
    timings["stats"] = {}
    with ExitStack() as resources, closing(Frames(video,(w,h))) as frames, (dest/"frames.csv").open("w",newline="") as file:
        session_id = None

        def new_track():
            nonlocal session_id
            if session_id is None:
                session_id = tracker.handle_request(dict(type="start_session", resource_path=str(video),
                                                         offload_video_to_cpu=True))["session_id"]
                resources.callback(tracker.handle_request, dict(type="close_session", session_id=session_id))
            else:
                tracker.handle_request(dict(type="reset_session", session_id=session_id))
            return session_id

        log = csv.writer(file)
        log.writerow(["frame","id","boxes_index","status","detector_xyxy","pre_correction_iou",
                      "housing_pixels","chunk_id","detector_score"] + (["roi_result"] if args.roi_refine else []))
        if args.roi_refine:
            timings.update(roi_attempts=0, roi_accepted=0, roi_seconds=0.0)
        boxes_by_id = {}
        for track in tracks:
            origin = frame_origin(track,cam["frames"],args.layout,args.frame_offset)
            boxes_by_id[track["id"]] = {origin+i:pixel_box(raw,w,h) for i,raw in enumerate(track["boxes"])
                                       if raw is not None and 0 <= origin+i < cam["frames"]}
        started = perf_counter()
        ranked = seed_candidates(frames, boxes_by_id, first, stop)
        timings["seed"] = perf_counter() - started
        for track in tracks:
            started = perf_counter()
            obj = track["id"]
            origin = frame_origin(track,cam["frames"],args.layout,args.frame_offset)
            seq = track["boxes"]
            boxes = boxes_by_id[obj]
            bounds = (min(boxes), max(boxes)) if boxes else None
            folder = dest / str(obj)
            folder.mkdir()
            if save_png:
                (folder / "housing").mkdir()
            entries = [(None, None)] * (stop-first)
            stats = {"frames": 0, "corrections": 0, "correction_time": 0.0}
            timings["stats"][obj] = stats
            done = set()
            storage_seconds = 0.0
            record_seconds = 0.0
            def record(f, mask, status, iou=None, roi_result=""):
                nonlocal storage_seconds, record_seconds
                record_started = perf_counter()
                i = f-origin
                index = i if 0<=i<len(seq) else "-"
                chunk_id, score = "", ""
                if "provenance" in track:
                    entry = track["provenance"].get(i)
                    chunk_id,index,score = entry if entry else ("","-","")
                storage_start = perf_counter()
                if save_png:
                    save_frame(dest,obj,f,mask)
                pixels = 0
                rect, packed = None, None
                if status not in ("outside", "no_seed", "not_visible", "extrapolation_rejected", "rejected"):
                    x,y,r,b = mask_rect(mask)
                    if r > x and b > y:
                        rect = (x,y,r,b)
                        roi = mask[y:b,x:r]
                        pixels = np.count_nonzero(roi)
                        if not save_png or not args.no_preview:
                            packed = np.packbits(roi)
                entries[f-first] = (rect, packed)
                storage_seconds += perf_counter() - storage_start
                log.writerow([f,obj,index,status,boxes.get(f),iou,pixels,chunk_id,score]
                             + ([roi_result] if args.roi_refine else []))
                if not args.no_preview:
                    label = status + (" +ROI" if roi_result == "accepted" else "")
                    records[f].append((obj,index,boxes.get(f),label,rect,packed))
                done.add(f)
                record_seconds += perf_counter() - record_started

            candidates = ranked[obj]
            outside = (f for f in boxes if not first <= f < stop)
            candidates.extend(sorted(outside, key=lambda f: max(first-f, f-stop+1, 0)))
            if bounds and (bounds[0] - max_extra >= stop or bounds[1] + max_extra < first):
                candidates = []
            for seed_frame in candidates:
                mask = fresh_mask(frames.read(seed_frame),boxes[seed_frame],segment)
                if box_iou(mask_rect(mask),boxes[seed_frame]) < args.iou:
                    continue
                if first <= seed_frame < stop:
                    record(seed_frame,mask,"seed")
                left = max(first, bounds[0] - max_extra)
                right = min(stop - 1, bounds[1] + max_extra)
                if left > right:
                    break
                for step,end,edge in ((-1,left,bounds[0]), (1,right,bounds[1])):
                    if (end-seed_frame)*step <= 0:
                        continue
                    if args.roi_refine:
                        history = deque([(seed_frame, mask_rect(mask))], maxlen=2)
                    with closing(propagate(tracker,new_track,obj,seed_frame,mask,end,step,
                                           frames,boxes,segment,args.iou,stats)) as results:
                        for f,pred,status,iou in check_extrapolation(
                                results, seed_frame, mask, edge, boxes[edge], step,
                                args.max_untrusted_frames):
                            roi_result = ""
                            if args.roi_refine and status in ("propagated", "extrapolated", "reseed"):
                                roi_start = perf_counter()
                                original = mask_rect(pred)
                                if first <= f < stop and status != "reseed" and original[2] > original[0]:
                                    pred, roi_result = refine_small_mask(
                                        frames, segment, f, pred, original, boxes.get(f), history, args)
                                    timings["roi_attempts"] += int(bool(roi_result))
                                    timings["roi_accepted"] += int(roi_result == "accepted")
                                if original[2] > original[0]:
                                    history.append((f, original))
                                timings["roi_seconds"] += perf_counter() - roi_start
                            if first <= f < stop:
                                record(f,pred,status,iou,roi_result)
                break
            empty = np.zeros((h,w),bool)
            for f in range(first,stop):
                if f not in done:
                    record(f,empty,"no_seed" if f in boxes else "outside")
            if not save_png:
                storage_start = perf_counter()
                save_masks(folder / "housing.npz", (h,w), first, entries)
                write_time = perf_counter() - storage_start
                storage_seconds += write_time
                record_seconds += write_time
            total = perf_counter() - started
            id_seconds[obj] = (total - record_seconds, storage_seconds, total)
    if args.no_preview:
        timings["preview"] = 0.0
        return None
    started = perf_counter()
    codec = render_preview(video,dest,records,first,stop)
    timings["preview"] = perf_counter() - started
    return codec


def print_timing_summary(summaries, elapsed):
    def percent(part, whole):
        return 100 * part / whole if whole else 0.0

    lines = ["", "========== 运行耗时汇总 =========="]
    run_storage = 0.0
    for target, timings in summaries:
        lines.extend(["", f"样本 {target.name}", f"种子评分：{timings['seed']:.2f} 秒",
                      f"ID   跟踪(s)   {timings['format']}处理(s)   ID总计(s)   保存占比   传播帧数   重分割次数   重分割(s)"])
        sample_storage = 0.0
        for obj, (tracking, storage, total) in timings["ids"].items():
            stats = timings["stats"][obj]
            lines.append(f"{obj:>3} {tracking:>9.2f} {storage:>10.2f} {total:>10.2f} "
                         f"{percent(storage,total):>8.1f}% {stats['frames']:>8} "
                         f"{stats['corrections']:>10} {stats['correction_time']:>10.2f}")
            sample_storage += storage
        run_storage += sample_storage
        if "roi_attempts" in timings:
            lines.append(f"ROI 精分割：尝试 {timings['roi_attempts']} 次，替换 {timings['roi_accepted']} 次，"
                         f"耗时 {timings['roi_seconds']:.2f} 秒（已计入跟踪）")
        lines.extend([f"所有 ID 合计：{sum(t[2] for t in timings['ids'].values()):.2f} 秒",
                      f"掩码处理与写入：{sample_storage:.2f} 秒，占样本总耗时 {percent(sample_storage,timings['total']):.1f}%",
                      f"预览生成：{timings['preview']:.2f} 秒",
                      f"样本总耗时：{timings['total']:.2f} 秒",
                      f"输出目录：{target}"])
    lines.append(f"\n整次运行（含索引读取和模型加载）：{elapsed:.2f} 秒")
    lines.append(f"整次掩码处理与写入：{run_storage:.2f} 秒，占整次运行 {percent(run_storage,elapsed):.1f}%")
    print("\n".join(lines), flush=True)


def main():
    run_started = perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path, nargs="?",
                   default=os.environ.get("SAM3_INDEX") or DEFAULT_INDEX,
                   help=f"JSON index (default: SAM3_INDEX or {DEFAULT_INDEX})")
    p.add_argument("output",type=Path,help="Parent of new per-sample output directories")
    p.add_argument("--mask-format", choices=("npz", "png"), default="npz")
    p.add_argument("--no-preview", action="store_true", help="Skip preview video encoding")
    p.add_argument("--sample-id")
    p.add_argument("--count",type=int,help="Number of eligible cam_1 samples (default: one per GPU)")
    p.add_argument("--gpus",type=int,nargs="+",help="GPU indices within the visible devices, e.g. --gpus 0 1 2")
    p.add_argument("--start",type=int,default=0,help="Zero-based output start (default 0)")
    p.add_argument("--frames",type=int,help="Maximum preview and mask frames per sample")
    p.add_argument("--checkpoint",type=Path,default=Path("weights/sam3.pt"))
    p.add_argument("--iou",type=float,default=.35)
    p.add_argument("--roi-refine", action="store_true", help="Refine small propagated masks on local image crops")
    p.add_argument("--roi-short-side", type=int, default=24, help="Refine mask boxes shorter than this many pixels")
    p.add_argument("--roi-interval", type=int, default=1, help="Refine every Nth source frame (default 1)")
    p.add_argument("--max-extrapolation-seconds", type=float,
                   help="Optional time limit per side beyond RF-DETR boxes (default: unlimited, 0 disables extrapolation)")
    p.add_argument("--max-untrusted-frames", type=int, default=5,
                   help="Stop a tail after this many consecutive empty or unstable masks (default: 5)")
    p.add_argument("--layout",choices=["auto","video","range"],default="auto")
    p.add_argument("--frame-offset",type=int,default=0)
    a = p.parse_args()
    if a.roi_short_side < 1 or a.roi_interval < 1:
        p.error("ROI short side and interval must be positive")
    devices = []
    if a.gpus:
        if min(a.gpus)<0 or len(set(a.gpus)) != len(a.gpus):
            p.error("GPU indices must be distinct and nonnegative")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            devices = list(map(str, a.gpus))
        else:
            pool = [s.strip() for s in visible.split(",") if s.strip() and s.strip() != "-1"]
            if max(a.gpus) >= len(pool):
                p.error("GPU index outside CUDA_VISIBLE_DEVICES")
            devices = [pool[i] for i in a.gpus]
    if a.count is None:
        a.count = 1 if a.sample_id else len(devices) or 1
    if not 0<a.iou<=1 or a.count<1 or (a.frames is not None and a.frames<1) or (a.start is not None and a.start<0):
        p.error("Invalid IoU threshold, sample count or frame window")
    limit = a.max_extrapolation_seconds
    if (limit is not None and (not math.isfinite(limit) or limit < 0)) or a.max_untrusted_frames < 1:
        p.error("Extrapolation seconds must be finite and nonnegative; untrusted frames must be positive")
    with a.index.open(encoding="utf-8-sig") as file:
        samples = index_samples(json.load(file), a.sample_id)
    selected = []
    for sample in samples:
        name = sample["sample_id"]
        if a.sample_id and name!=a.sample_id:
            continue
        cam = sample["cameras"].get("cam_1")
        if not cam:
            continue
        tracks = [t for t in cam["annotations"]["rfdetr"] if t["label"]=="traffic light"]
        ids = [t["id"] for t in tracks]
        if any(type(i) is not int for i in ids) or len(set(ids))!=len(ids):
            raise ValueError(f"{name}: expected unique integer track IDs")
        valid = []
        for track in tracks:
            origin = frame_origin(track, cam["frames"], a.layout, a.frame_offset)
            valid.extend(origin + i for i, box in enumerate(track["boxes"])
                         if box is not None and 0 <= origin + i < cam["frames"])
        if not valid:
            continue
        first = a.start
        stop = min(cam["frames"], first+a.frames) if a.frames else cam["frames"]
        if first >= stop:
            continue
        if devices and not a.sample_id and not any(first <= f < stop for f in valid):
            continue
        if Path(name).name!=name or name in ("",".",".."):
            raise ValueError("Invalid sample directory name")
        selected.append((name,cam,tracks,first,stop))
        if len(selected)>=a.count:
            break
    if not selected:
        p.error("No matching sample with usable boxes and a nonempty output window")
    if not a.checkpoint.is_file():
        p.error("Checkpoint file missing")
    del samples
    if not devices:
        return run_batch(a, selected, run_started)
    if len({s[0] for s in selected}) != len(selected):
        p.error("Duplicate sample IDs in GPU batch")
    if len(selected) < min(len(devices), a.count):
        p.error(f"Only {len(selected)} eligible samples in this frame window")
    ctx = multiprocessing.get_context("spawn")
    workers = []
    try:
        for i, device in enumerate(devices[:len(selected)]):
            batch = selected[i::len(devices)]
            print(f"GPU {device} -> {', '.join(s[0] for s in batch)}", flush=True)
            proc = ctx.Process(target=run_batch, args=(a, batch, run_started, device))
            proc.start()
            workers.append(proc)
        for proc in workers:
            proc.join()
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
            proc.join()
    failed = [gpu for gpu, proc in zip(devices, workers) if proc.exitcode]
    if failed:
        raise SystemExit(f"Failed GPU workers: {failed}")
    print(f"全部 {len(selected)} 个样本并行总耗时 {perf_counter()-run_started:.2f} 秒")


def run_batch(a, selected, run_started, device=None):
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    from sam3.model_builder import build_sam3_video_predictor
    segment = make_segmenter(a.checkpoint)
    tracker = build_sam3_video_predictor(checkpoint_path=str(a.checkpoint),gpus_to_use=[0],
                                         apply_temporal_disambiguation=False)
    a.output.mkdir(parents=True,exist_ok=True)
    summaries = []
    for name,cam,tracks,first,stop in selected:
        sample_started = perf_counter()
        timings = {}
        target = a.output/name
        if target.exists():
            raise FileExistsError(f"Choose a fresh output directory: {target}")
        video = Path(cam["video_path"])
        if not video.is_absolute():
            video = a.index.parent/video
        with TemporaryDirectory(dir=a.output) as temp:
            dest = Path(temp)/"result"
            dest.mkdir()
            print(f"{name}: frames [{first}, {stop})",flush=True)
            run_sample(video,dest,cam,tracks,first,stop,a,segment,tracker,timings=timings)
            dest.rename(target)
        timings["total"] = perf_counter() - sample_started
        summaries.append((target, timings))
    print_timing_summary(summaries, perf_counter() - run_started)


if __name__=="__main__":
    main()
