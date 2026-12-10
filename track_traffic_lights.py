"""Detect and track traffic lights in an MP4 with Meta's pretrained SAM 3."""

import argparse
import math
from pathlib import Path


def detect_and_track(video, checkpoint):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3 video inference requires a CUDA-enabled PyTorch GPU.")

    from sam3.model_builder import build_sam3_video_predictor

    predictor = build_sam3_video_predictor(
        checkpoint_path=str(checkpoint) if checkpoint else None,
        gpus_to_use=[0],
    )
    session_id = predictor.handle_request({
        "type": "start_session",
        "resource_path": str(video),
        "offload_video_to_cpu": True,
    })["session_id"]

    detections = {}
    try:
        predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": 0,
            "text": "traffic light",
        })
        for result in predictor.handle_stream_request({
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": "forward",
            "start_frame_index": 0,
        }):
            output = result["outputs"]
            detections[result["frame_index"]] = (
                output["out_obj_ids"], output["out_boxes_xywh"]
            )
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})
    return detections


def write_video(video, output, detections):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Could not read video frames or FPS: {video}")

        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (width, height))
        try:
            if not writer.isOpened():
                raise RuntimeError(f"Could not open MP4 output: {output}")

            frame_index = 0
            color = (0, 220, 255)
            while ok:
                ids, boxes = detections.get(frame_index, ((), ()))
                for obj_id, (x, y, w, h) in zip(ids, boxes, strict=True):
                    # SAM 3 returns normalized top-left x/y and width/height.
                    left = max(0, min(width - 1, round(x * width)))
                    top = max(0, min(height - 1, round(y * height)))
                    right = max(left, min(width - 1, round((x + w) * width)))
                    bottom = max(top, min(height - 1, round((y + h) * height)))
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(frame, f"ID {obj_id}", (left, max(15, top - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
                writer.write(frame)
                frame_index += 1
                ok, frame = capture.read()
        finally:
            writer.release()
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input MP4 video")
    parser.add_argument("output", type=Path, help="Output MP4 video")
    parser.add_argument("--checkpoint", type=Path, help="Local sam3.pt; defaults to Hugging Face")
    args = parser.parse_args()

    if not args.input.is_file() or args.input.suffix.lower() != ".mp4":
        parser.error("input must be an existing MP4 file")
    if args.output.suffix.lower() != ".mp4":
        parser.error("output must have an .mp4 extension")
    if args.output.exists() or args.input.resolve() == args.output.resolve():
        parser.error("output must be a new path")
    if not args.output.parent.is_dir():
        parser.error("output directory must already exist")
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error("checkpoint file does not exist")

    detections = detect_and_track(args.input, args.checkpoint)
    write_video(args.input, args.output, detections)
    annotated_frames = sum(len(ids) > 0 for ids, _ in detections.values())
    print(f"Saved {args.output} ({annotated_frames} frames with detections)")


if __name__ == "__main__":
    main()
