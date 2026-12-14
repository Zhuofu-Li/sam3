"""Compare saved OpenCV and Decord runs. Agreement is not ground-truth accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np

from mask_archive import MaskArchive


def compare(before, after):
    a, b = [json.loads((d/"benchmark.json").read_text(encoding="utf8")) for d in (before, after)]
    if a.get("skipped") or b.get("skipped"):
        raise ValueError("Cannot compare incomplete runs. See skipped in benchmark.json.")
    decoder = b["config"].pop("decoder", None)
    if a["config"].pop("decoder", "opencv") != "opencv" or decoder not in ("decord-cpu","decord-gpu"):
        raise ValueError("Expected OpenCV followed by Decord")
    b["config"].pop("decode_threads", None)
    if a["mode"] != b["mode"] or a["config"] != b["config"] or a["config"]["mask_format"] != "npz":
        raise ValueError("Use matching sample IDs, parameters, GPUs and NPZ output")
    scores = []
    lost = gained = changed = 0
    worst = None
    for name, first, stop, ids in a["config"]["videos"]:
        for obj in ids:
            old, new = [MaskArchive(d/name/str(obj)/"housing.npz") for d in (before, after)]
            if old.shape != new.shape or any(m.first_frame != first or len(m) != stop-first for m in (old,new)):
                raise ValueError(f"Unaligned masks: {name}/{obj}")
            for i in range(stop-first):
                x, y = old.offsets[i+1] > old.offsets[i], new.offsets[i+1] > new.offsets[i]
                if not x and not y:
                    continue
                if x and y:
                    p, q = old[first+i], new[first+i]
                    score = np.count_nonzero(p & q) / np.count_nonzero(p | q)
                else:
                    score = 0.0
                    lost += int(x)
                    gained += int(y)
                scores.append(score)
                if score < 1:
                    changed += 1
                    if worst is None or score < worst[0]:
                        worst = (score, name, obj, first+i)
    print(f"OpenCV {a['elapsed']:.2f}s / {decoder} {b['elapsed']:.2f}s = {a['elapsed']/b['elapsed']:.3f}x")
    if not scores:
        print("两组均无非空掩码，无法比较。")
        return
    print(f"排除双方都为空的帧后共 {len(scores)} 个目标帧，平均掩码 IoU {np.mean(scores):.5f}，"
          f"变化 {changed}，变空 {lost}，从空变非空 {gained}")
    if worst:
        print(f"最低 IoU {worst[0]:.4f}  样本 {worst[1]}  ID {worst[2]}  原始帧 {worst[3]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opencv", type=Path)
    parser.add_argument("decord", type=Path)
    args = parser.parse_args()
    compare(args.opencv, args.decord)
