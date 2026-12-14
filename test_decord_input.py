"""Validate frame order, reuse and error handling without CUDA or real weights."""
import tempfile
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


class DecordTest(unittest.TestCase):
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

    def test_mismatch_restores_reader(self):
        original = cv2.VideoCapture
        source = DecordInput("bad.mp4", dict(width=64, height=24, frames=31), {}, range(0))
        with patch("decord_input.open_cpu_reader", return_value=Reader(1)):
            with self.assertRaises(ValueError), source.during_session_start():
                cv2.VideoCapture("bad.mp4")
        self.assertIs(cv2.VideoCapture, original)


if __name__ == "__main__":
    unittest.main()
