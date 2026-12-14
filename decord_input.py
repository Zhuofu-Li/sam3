"""One sequential Decord pass per SAM3 session, including prompt crops."""
from contextlib import contextmanager
from pathlib import Path
from threading import get_ident
from time import perf_counter

import cv2
import numpy as np

from inspect_cam_masks import crop_bounds

FRAME_TOLERANCE = 4


class FrameCountMismatch(ValueError):
    """The indexed video length disagrees with Decord's count or end of stream."""


def open_cpu_reader(path, threads):
    import decord
    return decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=threads,
                              fault_tol="0.00000001")


def open_gpu_reader(path):
    try:
        import decord
        # Each worker sees only its assigned GPU via CUDA_VISIBLE_DEVICES.
        return decord.VideoReader(str(path), ctx=decord.gpu(0), num_threads=1,
                                  fault_tol="0.00000001")
    except Exception as exc:
        raise RuntimeError(
            f"Cannot open {path} with CUDA Decord. Check NVDEC, codec and CUDA build "
            "(bash setup_decord_gpu.sh), or select --decoder opencv."
        ) from exc


class DecordInput:
    def __init__(self, path, cam, boxes_by_id, preview_range, decoder="decord-cpu", threads=2):
        self.decoder = decoder
        self.threads = threads
        self.path = Path(path).resolve()
        self.w, self.h = cam["width"], cam["height"]
        self.indexed_count = self.count = cam["frames"]
        self.preview_range = preview_range
        self.regions = {}
        for boxes in boxes_by_id.values():
            for f, box in boxes.items():
                if f not in preview_range:
                    self.regions.setdefault(f, set()).add(crop_bounds(box, self.w, self.h))
        self.full = {}
        self.crops = {}
        self.index = 0
        self.reader = None
        self.seconds = 0.0
        self.cache_bytes = 0

    @contextmanager
    def during_session_start(self):
        # Upstream imports cv2 inside its synchronous file loader. Route only
        # this worker thread and this file, preserving upstream preprocessing.
        original = cv2.VideoCapture
        owner = get_ident()

        def capture(path, *args, **kwargs):
            if (get_ident() != owner or not isinstance(path, (str, Path))
                    or Path(path).resolve() != self.path):
                return original(path, *args, **kwargs)
            if self.reader is not None or self.index:
                raise RuntimeError("SAM3 requested a second video reader")
            start = perf_counter()
            self.reader = (open_cpu_reader(path, self.threads) if self.decoder == "decord-cpu"
                           else open_gpu_reader(path))
            self.count = len(self.reader)
            if not self.count or abs(self.count - self.indexed_count) > FRAME_TOLERANCE:
                raise FrameCountMismatch(f"Decord reports {self.count} frames, index has {self.indexed_count}")
            self.seconds += perf_counter() - start
            return self

        cv2.VideoCapture = capture
        try:
            yield
            if self.index != self.count:
                raise RuntimeError(f"Expected {self.count} Decord frames, got {self.index}. "
                                   "Check SAM3 loader compatibility or use --decoder opencv.")
        finally:
            cv2.VideoCapture = original
            self.release()

    def isOpened(self):
        return self.reader is not None

    def get(self, key):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.w, cv2.CAP_PROP_FRAME_HEIGHT: self.h,
                cv2.CAP_PROP_FRAME_COUNT: self.count}.get(key, 0)

    def release(self):
        self.reader = None

    def read(self, index=None):
        if index is not None:
            # Downstream consumers only inspect the indexed crops. Construct
            # the original coordinate system without retaining full images.
            if index in self.full:
                return self.full[index]
            canvas = np.zeros((self.h, self.w, 3), dtype=np.uint8)
            for (x, y, r, b), crop in self.crops[index]:
                canvas[y:b, x:r] = crop
            return canvas
        if self.index == self.count:
            return False, None
        started = perf_counter()
        f = self.index
        try:
            decoded = self.reader.next()
        except StopIteration as exc:
            raise FrameCountMismatch(f"Decord ended after {f} frames, reported {self.count}, "
                                     f"index has {self.indexed_count}") from exc
        expected = 1 if self.decoder == "decord-cpu" else 2  # DLPack CPU / CUDA
        if decoded.ctx.device_type != expected:
            raise RuntimeError(f"Unexpected frame device for {self.decoder}: {decoded.ctx}")
        rgb = decoded.asnumpy()
        if rgb.shape != (self.h, self.w, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Unexpected Decord frame {f}: {rgb.shape} {rgb.dtype}")
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if f in self.preview_range:
            self.full[f] = image
            self.cache_bytes += image.nbytes
        elif f in self.regions:
            self.crops[f] = []
            for x, y, r, b in self.regions[f]:
                crop = image[y:b, x:r].copy()
                self.crops[f].append(((x, y, r, b), crop))
                self.cache_bytes += crop.nbytes
        self.index += 1
        self.seconds += perf_counter() - started
        return True, image

    def preview_frame(self, f):
        return self.full[f].copy()
