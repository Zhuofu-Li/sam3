"""Validate frame order, reuse and error handling without CUDA or real weights."""
import json
import tempfile
from time import perf_counter
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import propagate_cam_masks as app
from decord_input import DecordInput
from inspect_cam_masks import crop_bounds
from mask_archive import MaskArchive
from test_joint_propagation import FakeFrames, Tracker, sample_tracks, segment


class Reader:
    def __init__(self, device_type=2):
        self.device_type = device_type
        self.i = 0

    def __len__(self):
        return 30

    def next(self):
        f = self.i
        self.i += 1
        rgb = np.full((24, 64, 3), (f, 60, 130), np.uint8)
        return SimpleNamespace(ctx=SimpleNamespace(device_type=self.device_type), asnumpy=lambda: rgb)


class LoadingTracker(Tracker):
    def handle_request(self, req):
        if req["type"] == "start_session":
            cap = cv2.VideoCapture(req["resource_path"])
            assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) == 30
            for f in range(30):
                ok, image = cap.read()
                assert ok and tuple(image[0,0]) == (130,60,f)
            assert cap.read() == (False, None)
            cap.release()
        return super().handle_request(req)


def simulated_worker(args, device, connection):
    def process_jobs(a, jobs, gpu):
        for job in jobs:
            target = a.output/job[0]
            target.mkdir()
            marker = "skipped.json" if job[0] in a.bad else "timing.json"
            (target/marker).write_text("{}", encoding="utf8")

    with patch.object(app, "run_batch", process_jobs):
        app.gpu_worker(args, device, connection)


class DecordTest(unittest.TestCase):
    def test_dynamic_replacements(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "gpu_worker", simulated_worker):
            args = SimpleNamespace(output=Path(tmp), bad={"0", "4", "31", "32"})
            selected = [(str(i),) for i in range(32)]
            candidates = ((str(i),) for i in range(32, 50))
            app.run_workers(args, ["0", "1", "2"], selected, candidates)
            self.assertEqual(len(selected), 36)
            self.assertEqual(len(list(args.output.glob("*/timing.json"))), 32)
            self.assertEqual({p.parent.name for p in args.output.glob("*/skipped.json")}, args.bad)

    def test_batch_skips_mismatch_and_continues(self):
        # Keep PyTorch loaded when patch.dict restores sys.modules.
        import torch

        cam = dict(video_path="clip.mp4", fps=4, width=64, height=24, frames=30)
        selected = [("bad", cam, sample_tracks(), 0, 30), ("good", cam, sample_tracks(), 0, 30)]
        short = Reader(1)
        model = SimpleNamespace(build_sam3_video_predictor=lambda **kwargs: LoadingTracker())
        modules = {"sam3.model_builder": model, "decord": SimpleNamespace(__version__="test")}
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", modules), \
                patch.object(app, "make_segmenter", return_value=segment), \
                patch("decord_input.open_cpu_reader", side_effect=[short, Reader(1)]), \
                patch.object(Reader, "__len__", lambda reader: 25 if reader is short else 30):
            args = SimpleNamespace(output=Path(tmp), index=Path("index.json"), checkpoint="test", count=1, frames=None,
                                   decoder="decord-cpu", decode_threads=2, joint_propagation=False,
                                   mask_format="npz", no_preview=True, layout="auto", frame_offset=0,
                                   max_extrapolation_seconds=3, iou=.4, max_untrusted_frames=5)
            started = perf_counter()
            candidates = iter([selected.pop(), ("unused",)])
            app.run_batch(args, app.local_jobs(args, selected, candidates))
            self.assertEqual(next(candidates), ("unused",))
            self.assertEqual(short.i, 0)
            self.assertFalse((args.output/"bad"/"frames.csv").exists())
            self.assertTrue((args.output/"good"/"1"/"housing.npz").exists())
            app.finish_run(args, selected, started, {}, None)
            report = json.loads((args.output/"benchmark.json").read_text(encoding="utf8"))
            self.assertEqual(list(report["samples"]), ["good"])
            self.assertIn("25", report["skipped"]["bad"]["reason"])
            self.assertAlmostEqual(report["video_fps"] * report["elapsed"], 30)
            with self.assertRaises(SystemExit):
                app.finish_run(args, selected[:1], started, {}, None)

    def test_shared(self):
        cam = dict(fps=4, width=64, height=24, frames=30)
        args = SimpleNamespace(mask_format="npz", layout="auto", frame_offset=0,
                               max_extrapolation_seconds=3, iou=.4, max_untrusted_frames=5, decode_threads=2)
        original = cv2.VideoCapture

        def check_segment(image, box):
            x,y,r,b = crop_bounds(box, 64, 24)
            crop = image[y:b,x:r]
            self.assertTrue(np.all(crop[:,:,0] == 130))
            self.assertTrue(np.all(crop[:,:,1] == 60))
            return segment(image, box)

        def preview(video, dest, records, first, stop, source):
            get, fps = source
            self.assertEqual(fps, 4)
            get(8)[:] = 0
            self.assertEqual(tuple(get(8)[0,0]), (130,60,8))

        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "Frames", FakeFrames):
            for mode in ("opencv", "decord-cpu", "decord-gpu"):
                args.decoder = mode
                for joint in (False, True):
                    args.joint_propagation = joint
                    for no_preview in (True, False):
                        if mode == "opencv" and not no_preview:
                            continue
                        args.no_preview = no_preview
                        path = Path(tmp)/f"{mode}-{joint}-{no_preview}"
                        path.mkdir()
                        reader = Reader(1 if mode == "decord-cpu" else 2)
                        opener = "open_cpu_reader" if mode == "decord-cpu" else "open_gpu_reader"
                        with patch("decord_input." + opener, return_value=reader) as opened, \
                                patch.object(app, "render_preview", side_effect=preview) as draw:
                            shared = mode != "opencv"
                            app.run_sample("clip.mp4", path, cam, sample_tracks(), 0, 30, args,
                                           check_segment if shared else segment, LoadingTracker() if shared else Tracker())
                            self.assertEqual(opened.call_count, int(shared))
                            self.assertEqual(reader.i, 30 if shared else 0)
                            self.assertEqual(draw.call_count, int(not no_preview))
                            self.assertIs(cv2.VideoCapture, original)
                        if shared:
                            for obj in range(1,5):
                                ref = MaskArchive(Path(tmp)/f"opencv-{joint}-True"/str(obj)/"housing.npz")
                                actual = MaskArchive(path/str(obj)/"housing.npz")
                                for f in range(30):
                                    np.testing.assert_array_equal(ref[f], actual[f])

    def test_adjusted_frame_window(self):
        args = SimpleNamespace(mask_format="npz", layout="auto", frame_offset=0, no_preview=False,
                               max_extrapolation_seconds=3, iou=.4, max_untrusted_frames=5,
                               decode_threads=2, joint_propagation=True, decoder="decord-cpu")
        for indexed, limit, expected in [(26, None, 30), (34, None, 30), (27, None, 30),
                                         (33, None, 30), (29, 29, 29), (31, 25, 25)]:
            cam = dict(fps=4, width=64, height=24, frames=indexed)
            args.frames = limit
            track = sample_tracks()[1]
            track["boxes"] = [None] * indexed
            track["boxes"][22] = track["boxes"][-1] = [20, 4, 28, 16]
            timings = {}
            with self.subTest(indexed=indexed), tempfile.TemporaryDirectory() as tmp, \
                    patch("decord_input.open_cpu_reader", return_value=Reader(1)), \
                    patch.object(app, "render_preview") as preview:
                dest = Path(tmp)
                app.run_sample("clip.mp4", dest, cam, [track], 0, min(indexed, limit or indexed),
                               args, segment, LoadingTracker(), timings=timings)
                self.assertEqual(len(MaskArchive(dest/"2"/"housing.npz")), expected)
                self.assertEqual(timings["output_stop"], expected)
                self.assertEqual(preview.call_args.args[4], expected)
                self.assertEqual(preview.call_args.args[5][0](expected-1)[0,0,2], expected-1)
                lines = (dest/"frames.csv").read_text().splitlines()
                self.assertEqual(len(lines), expected+1)
                if indexed == 27:
                    self.assertTrue(any(line.startswith("29,2,-,extrapolated,") for line in lines))

    def test_mismatch_restores_reader(self):
        original = cv2.VideoCapture
        source = DecordInput("bad.mp4", dict(width=64, height=24, frames=25), {}, range(0))
        with patch("decord_input.open_cpu_reader", return_value=Reader(1)):
            with self.assertRaises(ValueError), source.during_session_start():
                cv2.VideoCapture("bad.mp4")
        self.assertIs(cv2.VideoCapture, original)


if __name__ == "__main__":
    unittest.main()
