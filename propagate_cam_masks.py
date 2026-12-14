"""Propagate and correct cam_1 traffic-light masks from indexed RF-DETR boxes."""
import argparse
import csv
import json
import math
import multiprocessing
import os
from collections import deque
from contextlib import ExitStack, closing
from itertools import islice
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from decord_input import DecordInput, FRAME_TOLERANCE, FrameCountMismatch
from inspect_cam_masks import frame_origin, make_segmenter, pixel_box
from track_traffic_lights import write_video
from mask_archive import save_masks

DEFAULT_INDEX = (
    "/home/dataset/data/style_change/home/wlz/private_repro/lololololol/phase2/"
    "outputs/data_preprocess/detect/rfdetr_traffic_light_xxlarge_exp4/split_chunks/chunks.json"
)


def index_root(index, index_dir, key):
    return (index_dir / index.get("roots", {}).get(key, ".")).resolve()


def chunk_detections(chunk, frame_root):
    if "boxes_path" not in chunk:
        return chunk["boxes"], chunk["scores"]
    path = frame_root / chunk["boxes_path"]
    with np.load(path, allow_pickle=False) as data:
        if "boxes" in data.files:
            boxes = data["boxes"]
        elif data.files == ["arr_0"]:
            boxes = data["arr_0"]
        else:
            raise ValueError(f"{path}: missing boxes, found {data.files}")
        scores = data["scores"] if "scores" in data.files else None
        valid = data["valid"] if "valid" in data.files else None
    n = chunk["num_frames"]
    if boxes.shape != (n, 4):
        raise ValueError(f"{path}: expected boxes ({n}, 4), got {boxes.shape}")
    if scores is not None and scores.shape != (n,):
        raise ValueError(f"{path}: expected scores ({n},), got {scores.shape}")
    if valid is not None and valid.shape != (n,):
        raise ValueError(f"{path}: expected valid ({n},), got {valid.shape}")
    present = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    if valid is not None:
        present &= valid.astype(bool)
    rows = [box.tolist() if ok else None for box, ok in zip(boxes, present)]
    confidence = [None] * n if scores is None else [float(s) if np.isfinite(s) else None for s in scores]
    return rows, confidence


def index_samples(index, sample_id=None, *, index_dir=Path(".")):
    if "chunks" not in index:
        yield from index["samples"]
        return
    frame_root = index_root(index, index_dir, "frame_data")
    video_root = index_root(index, index_dir, "video")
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
        chunk_ids = set()
        for c in sorted(chunks, key=lambda c: (c["chunk_index"], c["chunk_id"])):
            if any(c[k] != head[k] for k in ("video_path","video_frames","width","height","fps")):
                raise ValueError(f"Inconsistent video metadata for {name}")
            begin, end = c["range"]
            chunk_id = c["chunk_id"]
            if not chunk_id or Path(chunk_id).name != chunk_id or chunk_id in chunk_ids:
                raise ValueError(f"Invalid or duplicate chunk ID: {chunk_id!r}")
            chunk_ids.add(chunk_id)
            boxes, scores = chunk_detections(c, frame_root)
            if not (0 <= begin < end <= count and
                    end-begin == c["num_frames"] == len(boxes) == len(scores)):
                raise ValueError(f"Invalid half-open range or array lengths: {c['chunk_id']}")
            obj = c["instance_id"]
            if obj not in tracks:
                tracks[obj] = dict(id=obj, label="traffic light", boxes=[None]*count,
                                   range=[0,count], provenance={}, chunks=[])
            track = tracks[obj]
            track["chunks"].append((chunk_id, begin, end))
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
        cam = {k:head[k] for k in ("width","height","fps")}
        cam["video_path"] = str(video_root / head["video_path"])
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


def run_direction(tracker, new_track, seeds, step, frames, boxes_by_id, segment,
                  args, stats, first, stop, max_extra, record, counters):
    """Process a group in temporal order. Only change session state between streams."""
    import torch

    starts, edges, ends, history, failures = {}, {}, {}, {}, {}
    for obj, (f, seed) in seeds.items():
        boxes = boxes_by_id[obj]
        edge = min(boxes) if step < 0 else max(boxes)
        end = max(first, edge-max_extra) if step < 0 else min(stop-1, edge+max_extra)
        if (end-f)*step <= 0:
            continue
        starts.setdefault(f, []).append(obj)
        edges[obj], ends[obj] = edge, end
        history[obj] = deque([(f, mask_rect(seed))], maxlen=2)
        failures[obj] = 0
    if not starts:
        return

    pending = sorted(starts, reverse=step > 0)
    active = set()
    updates = {}
    sid = None
    cursor = pending[-1]
    while pending or active:
        if not active:
            cursor = pending[-1]
            sid = new_track()
        elif updates and not args.joint_propagation:
            # Serial baseline: start from a clean state after each successful correction.
            sid = new_track()
        if pending and pending[-1] == cursor:
            for obj in starts[pending.pop()]:
                active.add(obj)
                updates[obj] = seeds[obj][1]
        for obj, mask in updates.items():
            tracker.handle_request(dict(type="add_mask", session_id=sid, frame_index=cursor,
                                        obj_id=obj, mask=torch.from_numpy(mask)))
        updates.clear()

        # Stop on the next scheduled join/exit, or earlier on correction or loss.
        events = [ends[obj] for obj in active] + pending[-1:]
        boundary = min(events) if step > 0 else max(events)
        stream = tracker.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
            start_frame_index=cursor, max_frame_num_to_track=abs(boundary-cursor)+1,
            propagation_direction="forward" if step == 1 else "backward",
            force_tracker_propagation=True))
        leaving = set()
        expected = cursor + step
        counters["streams"] += 1
        with closing(stream):
            for result in stream:
                f = int(result["frame_index"])
                if f == cursor:
                    continue
                if f != expected:
                    raise RuntimeError(f"Expected frame {expected}, got {f}")
                data = result["outputs"]
                indices = {int(obj): i for i, obj in enumerate(data["out_obj_ids"])}
                counters["stream_frames"] += 1
                counters["max_active"] = max(counters["max_active"], len(active))
                image = None
                for obj in sorted(active):
                    seed = seeds[obj][1]
                    mask = (np.asarray(data["out_binary_masks"][indices[obj]], dtype=bool)
                            if obj in indices else np.zeros_like(seed))
                    if mask.shape != seed.shape:
                        raise ValueError(f"Unexpected tracker mask shape {mask.shape}")
                    info = stats[obj]
                    info["frames"] += 1
                    boxes = boxes_by_id[obj]
                    status, iou = "propagated", None
                    if f in boxes:
                        iou = box_iou(mask_rect(mask), boxes[f])
                        if iou < args.iou:
                            started = perf_counter()
                            if image is None:
                                image = frames.read(f)
                            corrected = fresh_mask(image, boxes[f], segment)
                            info["corrections"] += 1
                            info["correction_time"] += perf_counter() - started
                            if box_iou(mask_rect(corrected), boxes[f]) >= args.iou:
                                mask, status = corrected, "reseed"
                                if f != ends[obj]:
                                    updates[obj] = corrected
                            else:
                                mask, status = np.zeros_like(seed), "rejected"

                    edge = edges[obj]
                    if (f-edge)*step > 0:
                        box = mask_rect(mask)
                        if box[2] > box[0] and follows_recent_motion(f, box, history[obj]):
                            history[obj].append((f, box))
                            failures[obj] = 0
                            status = "extrapolated"
                        else:
                            failures[obj] += 1
                            status = "not_visible" if box[2] == box[0] else "extrapolation_rejected"
                            mask = np.zeros_like(seed)
                    elif abs(f-edge) <= 1:
                        box = mask_rect(mask)
                        if box[2] > box[0]:
                            history[obj].append((f, box))
                        elif f == edge:
                            history[obj].append((f, boxes[edge]))
                    if first <= f < stop:
                        record(obj, f, mask, status, iou)
                    if f == ends[obj] or failures[obj] >= args.max_untrusted_frames:
                        leaving.add(obj)
                if f == boundary or updates or leaving:
                    cursor = f
                    break
                expected += step
            else:
                raise RuntimeError(f"Tracker ended before frame {boundary}")
        active.difference_update(leaving)
        if active:
            for obj in sorted(leaving):
                tracker.handle_request(dict(type="remove_object", session_id=sid,
                                            frame_index=cursor, obj_id=obj))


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


def save_frame(dest, obj, f, mask):
    path = dest / str(obj) / "housing" / f"{f:06d}.png"
    if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
        raise OSError(f"Cannot write {path}")


def render_preview(video, dest, records, first, stop, frame_source=None):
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
    return write_video(video,dest/"preview.mp4",{},overlay=overlay,frame_range=(first,stop),
                       frame_source=frame_source)


def run_sample(video, dest, cam, tracks, first, stop, args, segment, tracker, *, timings=None):
    if timings is None:
        timings = {}
    id_seconds = {}
    timings["ids"] = id_seconds
    w,h = cam["width"],cam["height"]
    fps = float(cam["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Indexed FPS must be positive to calculate extrapolation length")
    max_extra = math.floor(args.max_extrapolation_seconds * fps)
    save_png = args.mask_format == "png"
    timings["format"] = args.mask_format.upper()
    timings["stats"] = {}
    preview_source = None
    timings["decoder"] = args.decoder
    timings["session_load"] = 0.0
    with ExitStack() as resources, (dest/"frames.csv").open("w",newline="") as file:
        session_id = None
        session_used = False

        def start_session():
            nonlocal session_id
            started = perf_counter()
            session_id = tracker.handle_request(dict(type="start_session", resource_path=str(video),
                                                     offload_video_to_cpu=True))["session_id"]
            resources.callback(tracker.handle_request, dict(type="close_session", session_id=session_id))
            timings["session_load"] = perf_counter() - started

        def new_track():
            nonlocal session_used
            if session_used:
                tracker.handle_request(dict(type="reset_session", session_id=session_id))
            session_used = True
            return session_id

        log = csv.writer(file)
        log.writerow(["frame","id","boxes_index","status","detector_xyxy","pre_correction_iou",
                      "housing_pixels","chunk_id","detector_score"])
        boxes_by_id = {}
        for track in tracks:
            origin = frame_origin(track,cam["frames"],args.layout,args.frame_offset)
            boxes_by_id[track["id"]] = {origin+i:pixel_box(raw,w,h) for i,raw in enumerate(track["boxes"])
                                       if raw is not None and 0 <= origin+i < cam["frames"]}
        if args.decoder in ("decord-cpu", "decord-gpu"):
            # Reserve preview coverage for a longer tail, respecting explicit frame limits.
            limit = getattr(args, "frames", None)
            if stop == cam["frames"]:
                stop = first + limit if limit else stop + FRAME_TOLERANCE
            frames = DecordInput(video, cam, boxes_by_id, range(0) if args.no_preview else range(first, stop),
                                 decoder=args.decoder, threads=args.decode_threads)
            with frames.during_session_start():
                start_session()
            stop = min(stop, frames.count)
            if first >= stop:
                raise FrameCountMismatch(f"Output starts at {first}, video has only {frames.count} frames")
            if frames.count != cam["frames"]:
                print(f"{video} 索引 {cam['frames']} 帧，实际 {frames.count} 帧，输出 [{first}, {stop})", flush=True)
                for obj, boxes in boxes_by_id.items():
                    boxes_by_id[obj] = {f: box for f, box in boxes.items() if f < frames.count}
                if not any(boxes_by_id.values()):
                    raise FrameCountMismatch("All indexed boxes are outside the decoded video")
            timings.update(indexed_frames=cam["frames"], decoded_frames=frames.count)
            timings.update(decode_cache=frames.seconds, cache_bytes=frames.cache_bytes)
            if not args.no_preview:
                preview_source = (frames.preview_frame, fps)
        else:
            frames = resources.enter_context(closing(Frames(video,(w,h))))
            start_session()
        timings["output_stop"] = stop
        records = {f: [] for f in range(first,stop)}
        started = perf_counter()
        ranked = seed_candidates(frames, boxes_by_id, first, stop)
        timings["seed"] = perf_counter() - started
        timings.update(streams=0, stream_frames=0, max_active=0, joint=args.joint_propagation)
        empty = np.zeros((h,w),bool)
        origins = {t["id"]: frame_origin(t,cam["frames"],args.layout,args.frame_offset) for t in tracks}
        indexed = {t["id"]: t for t in tracks}
        groups = [list(indexed)] if args.joint_propagation else [[obj] for obj in indexed]
        for group in groups:
            started = perf_counter()
            seeds, entries, done = {}, {}, {}
            storage_seconds = record_seconds = 0.0

            def record(obj, f, mask, status, iou=None):
                nonlocal storage_seconds, record_seconds
                record_started = perf_counter()
                track, boxes = indexed[obj], boxes_by_id[obj]
                i = f-origins[obj]
                index = i if 0 <= i < len(track["boxes"]) else "-"
                chunk_id, score = "", ""
                if "provenance" in track:
                    chunk_id,index,score = track["provenance"].get(i, ("","-",""))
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
                        timings["stats"][obj]["nonempty"] += 1
                        if not save_png or not args.no_preview:
                            packed = np.packbits(roi)
                entries[obj][f-first] = (rect, packed)
                storage_seconds += perf_counter() - storage_start
                log.writerow([f,obj,index,status,boxes.get(f),iou,pixels,chunk_id,score])
                if not args.no_preview:
                    records[f].append((obj,index,boxes.get(f),status,rect,packed))
                done[obj].add(f)
                record_seconds += perf_counter() - record_started

            for obj in group:
                if save_png:
                    (dest / str(obj) / "housing").mkdir(parents=True)
                entries[obj] = [(None, None)] * (stop-first)
                done[obj] = set()
                timings["stats"][obj] = dict(frames=0, corrections=0, correction_time=0.0, nonempty=0)
                boxes = boxes_by_id[obj]
                if not boxes or min(boxes)-max_extra >= stop or max(boxes)+max_extra < first:
                    continue
                outside = (f for f in boxes if not first <= f < stop)
                candidates = ranked[obj] + sorted(outside, key=lambda f: max(first-f, f-stop+1, 0))
                for f in candidates:
                    mask = fresh_mask(frames.read(f), boxes[f], segment)
                    if box_iou(mask_rect(mask),boxes[f]) >= args.iou:
                        seeds[obj] = (f, mask)
                        if first <= f < stop:
                            record(obj,f,mask,"seed")
                        break

            for step in (-1, 1):
                run_direction(tracker, new_track, seeds, step, frames, boxes_by_id, segment,
                              args, timings["stats"], first, stop, max_extra, record, timings)
            for obj in group:
                for f in range(first,stop):
                    if f not in done[obj]:
                        record(obj,f,empty,"no_seed" if f in boxes_by_id[obj] else "outside")
                if not save_png:
                    storage_start = perf_counter()
                    if "chunks" in indexed[obj]:
                        for chunk_id, begin, end in indexed[obj]["chunks"]:
                            start = max(first, begin + origins[obj])
                            finish = min(stop, end + origins[obj])
                            if start < finish:
                                save_masks(dest / f"{chunk_id}.npz", (h,w), start,
                                           entries[obj][start-first:finish-first])
                    else:
                        (dest / str(obj)).mkdir()
                        save_masks(dest / str(obj) / "housing.npz", (h,w), first, entries[obj])
                    write_time = perf_counter() - storage_start
                    storage_seconds += write_time
                    record_seconds += write_time
            total = perf_counter() - started
            if not args.joint_propagation:
                id_seconds[group[0]] = (total - record_seconds, storage_seconds, total)
            timings["storage"] = timings.get("storage", 0.0) + storage_seconds
            timings["tracking"] = timings.get("tracking", 0.0) + total - record_seconds
    if args.no_preview:
        timings["preview"] = 0.0
        return None
    started = perf_counter()
    codec = render_preview(video,dest,records,first,stop,preview_source)
    timings["preview"] = perf_counter() - started
    return codec


def print_timing_summary(summaries, elapsed):
    lines = ["", "========== 工作进程耗时汇总 =========="]
    for target, t in summaries:
        lines.append(f"{target.name}  {t['decoder']}  SAM3 会话加载 {t['session_load']:.2f}s")
        if "decode_cache" in t:
            lines.append(f"  其中视频读取及缓存 {t['decode_cache']:.2f}s  原图缓存 {t['cache_bytes']/2**20:.1f} MiB")
        lines.append(f"样本 {target.name}  种子评分 {t['seed']:.2f}s  跟踪 {t['tracking']:.2f}s  "
                     f"{t['format']}处理 {t['storage']:.2f}s  预览 {t['preview']:.2f}s  总计 {t['total']:.2f}s")
        lines.append("ID   传播帧数  非空帧数  重分割次数  重分割(s)" +
                     ("" if t["joint"] else "   跟踪(s)  保存(s)  ID总计(s)  保存占比"))
        for obj, info in t["stats"].items():
            row = (f"{obj:>3} {info['frames']:>8} {info['nonempty']:>9} "
                   f"{info['corrections']:>9} {info['correction_time']:>10.2f}")
            if not t["joint"]:
                tr, save, total = t["ids"][obj]
                row += f" {tr:>9.2f} {save:>8.2f} {total:>9.2f} {100*save/max(total,1e-9):>7.1f}%"
            lines.append(row)
        lines.append(f"输出目录 {target}")
    lines.append(f"本进程耗时（含模型加载）{elapsed:.2f}s")
    print("\n".join(lines), flush=True)


def finish_run(a, selected, started, config, baseline):
    elapsed = perf_counter()-started
    rows, skipped = {}, {}
    frames = 0
    for name, _, _, first, stop in selected:
        target = a.output/name
        marker = target/"skipped.json"
        if marker.is_file():
            skipped[name] = json.loads(marker.read_text(encoding="utf8"))
            continue
        rows[name] = json.loads((target/"timing.json").read_text(encoding="utf8"))
        frames += rows[name]["output_stop"]-first
    config["videos"] = video_config(selected, rows, a.frames)
    tracking = sum(t["tracking"] for t in rows.values())
    mode = "joint" if a.joint_propagation else "serial"
    stats = [info for t in rows.values() for info in t["stats"].values()]
    report = dict(mode=mode, config=config, elapsed=elapsed, tracking=tracking,
                  samples_per_hour=len(rows)*3600/elapsed, video_fps=frames/elapsed,
                  object_frames=sum(s["frames"] for s in stats),
                  nonempty=sum(s["nonempty"] for s in stats),
                  corrections=sum(s["corrections"] for s in stats),
                  stream_frames=sum(t["stream_frames"] for t in rows.values()),
                  max_active=max((t["max_active"] for t in rows.values()), default=0),
                  samples=rows, skipped=skipped, requested=a.count, completed=len(rows))
    lines = [f"\n========== 成功 {len(rows)}，跳过 {len(skipped)} / {mode} / {a.decoder} ==========",
             f"整批实际耗时（含索引和模型加载）{elapsed:.2f}s  "
             f"吞吐 {report['samples_per_hour']:.2f} 视频/小时  {frames/elapsed:.2f} 原视频帧/秒",
             f"各样本累计跟踪 {tracking:.2f}s  保存 {sum(t['storage'] for t in rows.values()):.2f}s  "
             f"预览 {sum(t['preview'] for t in rows.values()):.2f}s",
             f"传播目标帧 {report['object_frames']}  非空目标帧 {report['nonempty']}  "
             f"重分割 {report['corrections']} 次  传播输出帧（不含起点）{report['stream_frames']}  "
             f"最大同时跟踪 {report['max_active']} 个 ID"]
    for gpu in sorted({t["gpu"] for t in rows.values()}):
        batch = [t for t in rows.values() if t["gpu"] == gpu]
        lines.append(f"GPU {gpu}  {len(batch)} 个样本  样本处理合计 {sum(t['total'] for t in batch):.2f}s")
    if baseline and (skipped or baseline.get("skipped")):
        lines.append("有样本被跳过，未计算加速比")
    elif baseline and baseline["config"] != config:
        lines.append("实际输出帧范围不一致，未计算加速比")
    elif baseline:
        ratio = baseline["elapsed"]/elapsed
        report["speedup"] = ratio
        lines.append(f"串行 {baseline['elapsed']:.2f}s / 联合 {elapsed:.2f}s = {ratio:.3f}x，"
                     f"实际耗时变化 {(elapsed/baseline['elapsed']-1)*100:+.1f}%")
        lines.append(f"累计跟踪 {baseline['tracking']:.2f}s → {tracking:.2f}s  "
                     f"非空目标帧 {baseline['nonempty']} → {report['nonempty']}  "
                     f"重分割 {baseline['corrections']} → {report['corrections']}")
    path = a.output/"benchmark.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("\n".join(lines + [f"计时报告 {path}"]), flush=True)
    if len(rows) < a.count:
        raise SystemExit(f"候选样本已用完，成功 {len(rows)}/{a.count}，缺少 {a.count-len(rows)} 条。")


def video_config(selected, rows, limit):
    videos = []
    for name, _, tracks, first, stop in selected:
        # Reapply this run's requested window even when checking a previous report.
        count = rows.get(name, {}).get("decoded_frames")
        if count is not None:
            stop = min(count, first + limit) if limit else count
        videos.append([name, first, stop, [track["id"] for track in tracks]])
    return videos


def eligible_samples(a, samples, devices):
    seen = set()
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
        if name in seen:
            raise ValueError(f"Duplicate sample ID: {name}")
        seen.add(name)
        yield name, cam, tracks, first, stop
        if a.sample_id:
            return


def add_replacement(selected, candidates):
    replacement = next(candidates, None)
    if replacement is not None:
        selected.append(replacement)


def local_jobs(a, selected, candidates):
    # A skipped job adds one slot to the end of the pending list.
    for job in selected:
        yield job
        if (a.output/job[0]/"skipped.json").is_file():
            add_replacement(selected, candidates)


def gpu_worker(a, device, connection):
    def jobs():
        for job in iter(connection.recv, None):
            yield job
            connection.send((a.output/job[0]/"skipped.json").is_file())

    with connection:
        run_batch(a, jobs(), device)


def run_workers(a, devices, selected, candidates):
    ctx = multiprocessing.get_context("spawn")
    workers = []
    active = {}
    dispatched = 0
    try:
        for device in devices[:len(selected)]:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=gpu_worker, args=(a, device, child))
            proc.start()
            child.close()
            workers.append((device, proc, parent))
            active[parent] = device
        ready = list(active)
        while active:
            for channel in ready:
                if dispatched == len(selected):
                    channel.send(None)
                    del active[channel]
                    continue
                job = selected[dispatched]
                print(f"GPU {active[channel]} -> {job[0]}", flush=True)
                channel.send(job)
                dispatched += 1
            if not active:
                break
            ready = []
            for channel in wait(active):
                try:
                    skipped = channel.recv()
                except (EOFError, ConnectionResetError):
                    del active[channel]
                    continue
                if skipped:
                    add_replacement(selected, candidates)
                ready.append(channel)
        for _, proc, _ in workers:
            proc.join()
    finally:
        for _, proc, channel in workers:
            channel.close()
            if proc.is_alive():
                proc.terminate()
            proc.join()
    failed = [device for device, proc, _ in workers if proc.exitcode]
    if failed:
        raise SystemExit(f"Failed GPU workers: {failed}")


def main():
    run_started = perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path, nargs="?",
                   default=os.environ.get("SAM3_INDEX") or DEFAULT_INDEX,
                   help=f"JSON index (default: SAM3_INDEX or {DEFAULT_INDEX})")
    p.add_argument("output",type=Path,help="Parent of new per-sample output directories")
    p.add_argument("--mask-format", choices=("npz", "png"), default="npz")
    p.add_argument("--no-preview", action="store_true", help="Skip preview video encoding")
    p.add_argument("--decoder", choices=("decord-cpu", "decord-gpu", "opencv"), default="decord-cpu",
                   help="Input decoder (default decord-cpu, SAM3 stays on GPU)")
    p.add_argument("--decode-threads", type=int, default=2, help="Decord CPU decode threads per worker")
    p.add_argument("--joint-propagation", action="store_true", help="Track overlapping IDs in one propagation stream")
    p.add_argument("--compare-with", type=Path, help="Serial benchmark.json for the same videos and settings")
    p.add_argument("--sample-id")
    p.add_argument("--count",type=int,help="Target number of successful cam_1 samples (default: one per GPU)")
    p.add_argument("--gpus",type=int,nargs="+",help="GPU indices within the visible devices, e.g. --gpus 0 1 2")
    p.add_argument("--start",type=int,default=0,help="Zero-based output start (default 0)")
    p.add_argument("--frames",type=int,help="Maximum preview and mask frames per sample")
    p.add_argument("--checkpoint",type=Path,default=Path("weights/sam3.pt"))
    p.add_argument("--iou", type=float, default=0.40,
                   help="Minimum box IoU for seeds, propagation and corrections (default: 0.40)")
    p.add_argument("--max-extrapolation-seconds", type=float, default=3.0,
                   help="Time limit per side beyond RF-DETR boxes (default: 3 seconds, 0 disables extrapolation)")
    p.add_argument("--max-untrusted-frames", type=int, default=5,
                   help="Stop a tail after this many consecutive empty or unstable masks (default: 5)")
    p.add_argument("--layout",choices=["auto","video","range"],default="auto")
    p.add_argument("--frame-offset",type=int,default=0)
    a = p.parse_args()
    if a.decode_threads < 1:
        p.error("--decode-threads must be positive")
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
    if not math.isfinite(limit) or limit < 0 or a.max_untrusted_frames < 1:
        p.error("Extrapolation seconds must be finite and nonnegative; untrusted frames must be positive")
    with a.index.open(encoding="utf-8-sig") as file:
        samples = index_samples(json.load(file), a.sample_id, index_dir=a.index.parent)
    candidates = eligible_samples(a, samples, devices)
    selected = list(islice(candidates, a.count))
    if not selected:
        p.error("No matching sample with usable boxes and a nonempty output window")
    if len(selected) < a.count:
        print(f"仅找到 {len(selected)} 个有效样本，少于请求的 {a.count} 个", flush=True)
    if not a.checkpoint.is_file():
        p.error("Checkpoint file missing")
    config = dict(index=str(a.index.resolve()), checkpoint=str(a.checkpoint.resolve()),
                  devices=devices, iou=a.iou, layout=a.layout, offset=a.frame_offset,
                  extra=limit, untrusted=a.max_untrusted_frames, preview=not a.no_preview,
                  mask_format=a.mask_format, decoder=a.decoder)
    if a.decoder == "decord-cpu":
        config["decode_threads"] = a.decode_threads
    baseline = None
    if a.compare_with:
        baseline = json.loads(a.compare_with.read_text(encoding="utf8"))
        if baseline.get("skipped"):
            p.error("Comparison requires a baseline without skipped samples")
        config["videos"] = video_config(selected, baseline["samples"], a.frames)
        if not a.joint_propagation or baseline.get("mode") != "serial" or baseline.get("config") != config:
            p.error("Comparison requires joint mode and a serial report with matching samples, devices and settings")
    if (a.output/"benchmark.json").exists() or any((a.output/name).exists() for name, *_ in selected):
        p.error("Results already exist. Choose a new output directory")
    if devices:
        run_workers(a, devices, selected, candidates)
    else:
        run_batch(a, local_jobs(a, selected, candidates))
    finish_run(a, selected, run_started, config, baseline)


def run_batch(a, selected, device=None):
    run_started = perf_counter()
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
    if a.decoder in ("decord-cpu", "decord-gpu"):
        try:
            import decord
        except (ImportError, OSError) as exc:
            if a.decoder == "decord-cpu":
                raise RuntimeError("Install Decord with .runtime/venv/bin/python -m pip install decord==0.6.0") from exc
            raise RuntimeError("Run bash setup_decord_gpu.sh or select --decoder opencv") from exc
        backend = f"CPU ({a.decode_threads} threads)" if a.decoder == "decord-cpu" else "GPU 0"
        print(f"Decord {decord.__version__} {backend} / SAM3 GPU (worker {device})", flush=True)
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
            try:
                run_sample(video,dest,cam,tracks,first,stop,a,segment,tracker,timings=timings)
            except FrameCountMismatch as exc:
                skipped = Path(temp)/"skipped"
                skipped.mkdir()
                info = dict(video=str(video), decoder=a.decoder, gpu=device or "default", reason=str(exc))
                (skipped/"skipped.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf8")
                skipped.rename(target)
                print(f"GPU {info['gpu']} 跳过 {name}，{exc}", flush=True)
                continue
            timings["total"] = perf_counter() - sample_started
            timings["gpu"] = device or "default"
            (dest/"timing.json").write_text(json.dumps(timings), encoding="utf8")
            dest.rename(target)
        print(f"GPU {timings['gpu']} {name} 跟踪 {timings['tracking']:.2f}s  样本总计 {timings['total']:.2f}s", flush=True)
        summaries.append((target, timings))
    print_timing_summary(summaries, perf_counter() - run_started)


if __name__=="__main__":
    main()
