"""Detect and track traffic lights in an MP4 with Meta's pretrained SAM 3."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory


MP4_ENCODERS = {
    "h264": "libx264",
    "hevc": "libx265",
    "mpeg4": "mpeg4",
    "av1": "libsvtav1",
    "vp9": "libvpx-vp9",
}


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


def write_video(video, output, detections, *, overlay=None, frame_range=None, frame_source=None):
    import av

    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        source_codec = stream.codec_context.name
        rate = stream.average_rate

    encoder = MP4_ENCODERS.get(source_codec)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        encoded = Path(temp_dir) / "encoded.mp4"
        if encoder and encoder != "libx265":
            try:
                encode_video(video, encoded, detections, encoder, rate, overlay, frame_range, frame_source)
            except (av.FFmpegError, av.codec.codec.UnknownCodecError) as error:
                print(f"Could not encode {source_codec} ({error}). Retrying with H.265.")
            else:
                encoded.rename(output)
                return source_codec

        encode_video(video, encoded, detections, "libx265", rate, overlay, frame_range, frame_source)
        encoded.rename(output)
        return "hevc"


def encode_video(video, output, detections, encoder, rate, overlay=None, frame_range=None, frame_source=None):
    import av
    import cv2
    from fractions import Fraction

    capture = cv2.VideoCapture(str(video)) if frame_source is None else None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) if capture is not None else frame_source[1]
        first, stop = frame_range if frame_range is not None else (0, None)
        if capture is not None and first and not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise RuntimeError(f"Cannot seek to frame {first}")
        ok, frame = capture.read() if capture is not None else (True, frame_source[0](first))
        if not ok or (not rate and (not math.isfinite(fps) or fps <= 0)):
            raise RuntimeError(f"Could not read video frames or FPS: {video}")

        height, width = frame.shape[:2]
        with av.open(str(output), mode="w", options={"movflags": "+faststart"}) as container:
            stream = container.add_stream(encoder, rate=rate or Fraction(fps).limit_denominator(100_000))
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv444p" if width % 2 or height % 2 else "yuv420p"
            if encoder == "libx265":
                stream.codec_context.codec_tag = "hvc1"
                stream.options = {"preset": "fast", "crf": "23", "x265-params": "log-level=error"}
            elif encoder == "libx264":
                stream.options = {"preset": "fast", "crf": "20"}

            frame_index = first
            color = (0, 220, 255)
            while ok:
                if overlay is not None:
                    overlay(frame_index, frame)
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
                encoded_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
                container.mux(stream.encode(encoded_frame))
                frame_index += 1
                if frame_index == stop:
                    break
                ok, frame = capture.read() if capture is not None else (True, frame_source[0](frame_index))
            if stop is not None and frame_index != stop:
                raise RuntimeError(f"Video ended before frame {stop}")
            container.mux(stream.encode())
    finally:
        if capture is not None:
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
    codec = write_video(args.input, args.output, detections)
    annotated_frames = sum(len(ids) > 0 for ids, _ in detections.values())
    print(f"Saved {args.output} (video codec: {codec}, {annotated_frames} frames with detections)")


if __name__ == "__main__":
    main()
