"""CPU scheduling regression tests. No weights or videos needed."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import propagate_cam_masks as app
from mask_archive import MaskArchive


class FakeFrames:
    def __init__(self, path, size):
        self.size = size

    def read(self, f):
        return np.full((*self.size[::-1], 3), f % 256, np.uint8)

    def close(self):
        pass


def segment(image, box):
    x, y, r, b = box
    return np.full((b-y, r-x), x != 50, bool)


class Tracker:
    def __init__(self):
        self.objects = {}
        self.events = []
        self.tracked = set()
        self.running = False

    def handle_request(self, req):
        assert not self.running
        kind = req["type"]
        obj = req.get("obj_id")
        self.events.append((kind, obj, req.get("frame_index"), sorted(self.objects)))
        if kind == "start_session":
            return {"session_id": "video"}
        if kind == "add_mask":
            self.objects[obj] = req["mask"].numpy()
        elif kind == "remove_object":
            del self.objects[obj]
        else:
            assert kind in ("reset_session", "close_session")
            self.objects.clear()

    def handle_stream_request(self, req):
        assert req["force_tracker_propagation"]
        self.running = True
        step = 1 if req["propagation_direction"] == "forward" else -1
        try:
            for i in range(req["max_frame_num_to_track"]):
                f = req["start_frame_index"] + step*i
                self.tracked.update((obj, f) for obj in self.objects)
                # Return reversed IDs. ID 1 needs correction at 7, then disappears.
                ids = [k for k in sorted(self.objects, reverse=True)
                       if not (k == 1 and (f == 7 or f > 12))]
                yield dict(frame_index=f, outputs=dict(
                    out_obj_ids=ids, out_binary_masks=[self.objects[k] for k in ids]))
        finally:
            self.running = False


def sample_tracks():
    tracks = []
    for obj, x, frames in [(1, 2, [7, 12]), (2, 20, [9]), (3, 35, [9]), (4, 50, [6])]:
        boxes = [[x, 4, x+8, 16] if f in frames else None for f in range(30)]
        tracks.append(dict(id=obj, label="traffic light", boxes=boxes, range=[0, 30]))
    return tracks


class JointTest(unittest.TestCase):
    @patch.object(app, "Frames", FakeFrames)
    def test_chunk_archives(self):
        from pick_frame_diff import subset
        from render_saved_preview import read_records

        args = SimpleNamespace(mask_format="npz", no_preview=True, layout="auto", decoder="opencv",
                               frame_offset=0, iou=.4,
                               joint_propagation=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"clip").mkdir()
            dest = root/"out"
            dest.mkdir()
            chunks = []
            for i, (begin, end) in enumerate([(186, 279), (277, 285), (285, 290)]):
                name = f"clip__cam_1__inst2__chunk{i}"
                path = f"clip/{name}.npz"
                n = end-begin
                boxes = np.tile([20+i, 4, 28+i, 16], (n, 1)).astype(np.float32)
                if i == 0:
                    boxes[1] = np.nan
                    boxes[4] = [2, 4, 10, 16]
                    np.savez(root/path, boxes=boxes)
                else:
                    np.savez(root/path, boxes=boxes, scores=np.ones(n, dtype=np.float32))
                chunks.append(dict(sample_id="clip", camera="cam_1", label="traffic light",
                                   instance_id=2, video_path="clip.mp4", video_frames=300,
                                   width=64, height=24, fps=4, chunk_id=name, chunk_index=i,
                                   range=[begin,end], num_frames=n, boxes_path=path))
            index = {"chunks": chunks}
            sample = next(app.index_samples(index, index_dir=root))
            index["roots"] = {"frame_data": str(root), "video": "../videos"}
            rooted = next(app.index_samples(index, index_dir=dest))
            self.assertEqual(rooted["cameras"]["cam_1"]["annotations"], sample["cameras"]["cam_1"]["annotations"])
            video = rooted["cameras"]["cam_1"]["video_path"]
            self.assertEqual(Path(video), root/"videos"/"clip.mp4")
            moved = subset(index, {"clip": (video,)}, dest)
            self.assertEqual(rooted, next(app.index_samples(moved, index_dir=root/"elsewhere")))
            index["roots"]["frame_data"] = ".."
            self.assertEqual(rooted, next(app.index_samples(index, index_dir=dest)))
            cam = sample["cameras"]["cam_1"]
            tracks = cam["annotations"]["rfdetr"]
            self.assertIsNone(tracks[0]["boxes"][1])
            self.assertEqual(tracks[0]["boxes"][91][0], 20)
            self.assertEqual(tracks[1]["boxes"][0][0], 21)
            tracker = Tracker()
            timing = {}
            def image_at(f):
                image = np.zeros((24, 64, 3), np.uint8)
                if f in (232, 281, 287):
                    image[:, ::2] = 255
                return image

            with patch.object(FakeFrames, "read", side_effect=image_at):
                app.run_sample(None, dest, cam, tracks, 0, 300, args, segment, tracker, timings=timing)
            (dest/"timing.json").write_text(json.dumps(timing))
            expected = set(range(186, 290))
            self.assertEqual(tracker.tracked, {(2, f) for f in expected})
            with (dest/"frames.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 93 + 8 + 5)
            for chunk, seed in zip(chunks, [232, 281, 287]):
                group = [row for row in rows if row["chunk_id"] == chunk["chunk_id"]]
                self.assertEqual([int(r["frame"]) for r in group if r["status"] == "seed"], [seed])
                self.assertEqual(sorted(int(r["frame"]) for r in group), list(range(*chunk["range"])))
            self.assertEqual(next(r for r in rows if r["frame"] == "190")["status"], "reseed")
            self.assertEqual(len(list(dest.rglob("*.npz"))), 3)
            a, b, c = [MaskArchive(dest/(chunk["chunk_id"]+".npz")) for chunk in chunks]
            self.assertEqual((a.first_frame, len(a)), (186, 93))
            for f in (185, 279):
                with self.assertRaises(IndexError):
                    a[f]
            self.assertEqual((b.first_frame, len(b)), (277, 8))
            self.assertEqual((c.first_frame, len(c)), (285, 5))
            self.assertTrue(a[186].any())
            self.assertEqual(app.mask_rect(a[278]), (20, 4, 28, 16))
            self.assertEqual(app.mask_rect(b[278]), (21, 4, 29, 16))
            records, first, stop = read_records(dest)
            self.assertEqual((first,stop), (0,300))
            self.assertEqual(len(records[278]), 2)
            self.assertIsNotNone(records[278][0][-1])

    @patch.object(app, "Frames", FakeFrames)
    def test_both_directions(self):
        args = SimpleNamespace(mask_format="npz", no_preview=True, layout="auto", decoder="opencv",
                               frame_offset=0, iou=.4)
        with tempfile.TemporaryDirectory() as tmp:
            outputs = []
            for joint in (False, True):
                args.joint_propagation = joint
                path = Path(tmp)/str(joint)
                path.mkdir()
                tracker = Tracker()
                timing = {}
                tracks = sample_tracks()
                tracks[1]["boxes"][6] = tracks[1]["boxes"][9]
                tracks[2]["boxes"][5] = tracks[2]["boxes"][9]
                app.run_sample(None, path, dict(fps=4, width=64, height=24, frames=30),
                               tracks, 0, 30, args, segment, tracker, timings=timing)
                with (path/"frames.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 120)
                status = {(int(r["id"]), int(r["frame"])): r["status"] for r in rows}
                self.assertEqual(len(status), 120)
                self.assertEqual(status[1, 7], "reseed")
                self.assertEqual(status[1, 13], "outside")
                self.assertEqual(status[2, 10], "outside")
                self.assertEqual(status[4, 6], "no_seed")
                self.assertEqual(timing["max_active"], 3 if joint else 1)
                if joint:
                    self.assertIn(("remove_object", 1, 7, [1, 2, 3]), tracker.events)
                    self.assertLess(timing["stream_frames"], serial_frames)
                else:
                    serial_frames = timing["stream_frames"]
                outputs.append(status)
            self.assertEqual(*outputs)
            for obj in range(1, 5):
                a, b = [MaskArchive(Path(tmp)/str(joint)/str(obj)/"housing.npz")
                        for joint in (False, True)]
                for f in range(30):
                    np.testing.assert_array_equal(a[f], b[f])


if __name__ == "__main__":
    unittest.main()
