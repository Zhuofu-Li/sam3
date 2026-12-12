"""Lossless binary masks indexed by original video frame number."""
import numpy as np


def save_masks(path, shape, first, entries):
    """Each entry is a tight XYXY rectangle and its row-major packed bits."""
    rects = np.zeros((len(entries), 4), dtype=np.int32)
    offsets = np.zeros(len(entries) + 1, dtype=np.int64)
    chunks = []
    for i, (rect, packed) in enumerate(entries):
        offsets[i + 1] = offsets[i]
        if rect is not None:
            rects[i] = rect
            chunks.append(packed)
            offsets[i + 1] += packed.size
    data = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint8)
    np.savez(path, shape=shape, first_frame=first, rects=rects, offsets=offsets, bits=data)


class MaskArchive:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.shape = tuple(map(int, archive["shape"]))
            self.first_frame = int(archive["first_frame"])
            self.rects = archive["rects"]
            self.offsets = archive["offsets"]
            self.bits = archive["bits"]

    def __len__(self):
        return len(self.rects)

    def __getitem__(self, frame):
        """Return a full-resolution boolean mask for a zero-based source frame."""
        i = frame - self.first_frame
        if not 0 <= i < len(self):
            raise IndexError(f"Frame {frame} outside saved window")
        result = np.zeros(self.shape, dtype=bool)
        start, stop = self.offsets[i:i+2]
        if stop > start:
            x, y, right, bottom = map(int, self.rects[i])
            width, height = right - x, bottom - y
            bits = np.unpackbits(self.bits[start:stop], count=width * height)
            result[y:bottom, x:right] = bits.reshape(height, width)
        return result
