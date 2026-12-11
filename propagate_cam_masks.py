"""Propagate and correct cam_1 traffic-light masks from indexed RF-DETR boxes."""
import argparse
import csv
import json
import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from inspect_cam_masks import emission_mask, frame_origin, make_segmenter, pixel_box
from track_traffic_lights import write_video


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
                rank = (box is not None, float(score) if score is not None else -1)
                prior = track["provenance"].get(f)
                if prior is None or rank > prior[0]:
                    track["boxes"][f] = box
                    track["provenance"][f] = (rank, c["chunk_id"], i, score)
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
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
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


def seed_candidates(frames, boxes):
    scores = []
    for f, box in boxes.items():
        x, y, r, b = box
        roi = frames.read(f)[y:b, x:r]
        sharpness = cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
        scores.append((math.sqrt((r-x)*(b-y)) * math.log1p(float(sharpness)), f))
    return [f for _, f in sorted(scores, reverse=True)]


def propagate(tracker, video, obj, seed_frame, seed, end, step, frames, boxes, segment, threshold):
    """Restart from the corrected mask so subsequent predictions use that correction."""
    import torch

    cursor, anchor = seed_frame, seed
    while cursor != end:
        sid = tracker.handle_request(dict(type="start_session", resource_path=str(video),
                                          offload_video_to_cpu=True))["session_id"]
        try:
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
                            corrected = fresh_mask(frames.read(f), boxes[f], segment)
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
        finally:
            tracker.handle_request(dict(type="close_session", session_id=sid))


def save_frame(dest, obj, f, image, mask):
    light = np.zeros_like(mask)
    if mask.any():
        x, y, r, b = mask_rect(mask)
        light[y:b,x:r] = emission_mask(image[y:b,x:r], mask[y:b,x:r])
    for kind, value in (("housing",mask), ("emission",light)):
        path = dest / str(obj) / kind / f"{f:06d}.png"
        if not cv2.imwrite(str(path), value.astype(np.uint8)*255):
            raise OSError(f"Cannot write {path}")
    return int(mask.sum()), int(light.sum())


def render_preview(video, dest, records, first, stop):
    def fit(image, w, h):
        ratio = min(w/image.shape[1], h/image.shape[0])
        scaled = cv2.resize(image, (max(1,round(image.shape[1]*ratio)), max(1,round(image.shape[0]*ratio))))
        panel = np.zeros((h,w,3), np.uint8)
        panel[:scaled.shape[0], :scaled.shape[1]] = scaled
        return panel

    def overlay(f, image):
        h,w = image.shape[:2]
        full, housing, edited = image.copy(), image.copy(), image.copy()
        rects, labels = [], []
        for obj, i, box, status in records[f]:
            label = f"ID {obj} i={i} {status}"
            if box:
                x,y,r,b = box
                cv2.rectangle(full,(x,y),(r-1,b-1),(0,230,255),2)
                cv2.putText(full,str(obj),(x,max(14,y-2)),0,.55,(0,230,255),1)
                rects.append(box)
            if status == "outside":
                continue
            labels.append(label)
            for kind, canvas, color in (("housing",housing,(255,190,0)),("emission",edited,(235,0,230))):
                path = dest / str(obj) / kind / f"{f:06d}.png"
                mask = cv2.imread(str(path),0) > 0
                if mask.any():
                    rects.append(mask_rect(mask))
                    canvas[mask] = .35*canvas[mask]+.65*np.array(color)
        if rects:
            x = max(0,min(q[0] for q in rects)-20)
            y = max(0,min(q[1] for q in rects)-20)
            r = min(w,max(q[2] for q in rects)+20)
            b = min(h,max(q[3] for q in rects)+20)
            housing, edited = housing[y:b,x:r], edited[y:b,x:r]
        pw = w//3
        for k,(canvas,title) in enumerate(((full,"RF-DETR"),(housing,"Housing"),(edited,"Emission edit"))):
            left,right = k*pw, (k+1)*pw if k<2 else w
            image[:,left:right] = fit(canvas,right-left,h)
            cv2.putText(image,f"{title}  f={f}",(left+3,18),0,.49,(255,255,255),1,cv2.LINE_AA)
        for j,label in enumerate(labels):
            cv2.putText(image,label,(3,h-6-16*j),0,.43,(255,255,255),1,cv2.LINE_AA)
    return write_video(video,dest/"preview.mp4",{},overlay=overlay,frame_range=(first,stop))


def run_sample(video, dest, cam, tracks, first, stop, args, segment, tracker):
    w,h = cam["width"],cam["height"]
    records = {f: [] for f in range(first,stop)}
    with closing(Frames(video,(w,h))) as frames, (dest/"frames.csv").open("w",newline="") as file:
        log = csv.writer(file)
        log.writerow(["frame","id","boxes_index","status","detector_xyxy","pre_correction_iou",
                      "housing_pixels","emission_pixels","chunk_id","detector_score"])
        for track in tracks:
            obj = track["id"]
            origin = frame_origin(track,cam["frames"],args.layout,args.frame_offset)
            seq = track["boxes"]
            boxes = {origin+i:pixel_box(raw,w,h) for i,raw in enumerate(seq)
                     if raw is not None and 0 <= origin+i < cam["frames"]}
            bounds = (min(boxes), max(boxes)) if boxes else None
            for kind in ("housing","emission"):
                (dest/str(obj)/kind).mkdir(parents=True)
            done = set()
            def record(f, mask, status, iou=None):
                i = f-origin
                index = i if 0<=i<len(seq) else "-"
                chunk_id, score = "", ""
                if "provenance" in track:
                    entry = track["provenance"].get(i)
                    chunk_id,index,score = entry[1:] if entry else ("","-","")
                if status == "propagated" and not bounds[0] <= f <= bounds[1]:
                    status = "extrapolated" if mask.any() else "not_visible"
                areas = save_frame(dest,obj,f,frames.read(f),mask)
                log.writerow([f,obj,index,status,boxes.get(f),iou,*areas,chunk_id,score])
                records[f].append((obj,index,boxes.get(f),status))
                done.add(f)

            inside = {f:b for f,b in boxes.items() if first <= f < stop}
            candidates = seed_candidates(frames,inside)
            outside = (f for f in boxes if f not in inside)
            candidates.extend(sorted(outside, key=lambda f: max(first-f, f-stop+1, 0)))
            for seed_frame in candidates:
                mask = fresh_mask(frames.read(seed_frame),boxes[seed_frame],segment)
                if box_iou(mask_rect(mask),boxes[seed_frame]) < args.iou:
                    continue
                if first <= seed_frame < stop:
                    record(seed_frame,mask,"seed")
                for step,end in ((-1,first),(1,stop-1)):
                    if (end-seed_frame)*step <= 0:
                        continue
                    for f,pred,status,iou in propagate(tracker,video,obj,seed_frame,mask,end,step,
                                                        frames,boxes,segment,args.iou):
                        if first <= f < stop:
                            record(f,pred,status,iou)
                break
            empty = np.zeros((h,w),bool)
            for f in range(first,stop):
                if f not in done:
                    record(f,empty,"no_seed" if f in boxes else "outside")
    return render_preview(video,dest,records,first,stop)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path)
    p.add_argument("output",type=Path,help="Parent of new per-sample output directories")
    p.add_argument("--sample-id")
    p.add_argument("--count",type=int,default=1,help="Number of eligible cam_1 samples")
    p.add_argument("--start",type=int,default=0,help="Zero-based output start (default 0)")
    p.add_argument("--frames",type=int,help="Maximum preview and mask frames per sample")
    p.add_argument("--checkpoint",type=Path,default=Path("weights/sam3.pt"))
    p.add_argument("--iou",type=float,default=.35)
    p.add_argument("--layout",choices=["auto","video","range"],default="auto")
    p.add_argument("--frame-offset",type=int,default=0)
    a = p.parse_args()
    if not 0<a.iou<=1 or a.count<1 or (a.frames is not None and a.frames<1) or (a.start is not None and a.start<0):
        p.error("Invalid IoU threshold, sample count or frame window")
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
        if Path(name).name!=name or name in ("",".",".."):
            raise ValueError("Invalid sample directory name")
        selected.append((name,cam,tracks,first,stop))
        if len(selected)>=a.count:
            break
    if not selected:
        p.error("No matching sample with usable boxes and a nonempty output window")
    if not a.checkpoint.is_file():
        p.error("Checkpoint file missing")
    from sam3.model_builder import build_sam3_video_predictor
    segment = make_segmenter(a.checkpoint)
    tracker = build_sam3_video_predictor(checkpoint_path=str(a.checkpoint),gpus_to_use=[0],
                                         apply_temporal_disambiguation=False)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,cam,tracks,first,stop in selected:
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
            run_sample(video,dest,cam,tracks,first,stop,a,segment,tracker)
            dest.rename(target)
        print(target/"preview.mp4",flush=True)


if __name__=="__main__":
    main()
