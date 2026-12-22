from __future__ import annotations

import math
from collections import deque


class KeyframeBuffer:
    def __init__(self, max_frames: int = 12):
        if max_frames < 3:
            raise ValueError("at least three frames are required")
        self._frames: deque[tuple[float, bytes]] = deque(maxlen=max_frames)

    def add(self, ts: float, jpeg: bytes):
        if not math.isfinite(ts):
            raise ValueError("invalid timestamp")
        if not isinstance(jpeg, bytes) or not jpeg.startswith(b"\xff\xd8"):
            raise ValueError("JPEG frame required")
        self._frames.append((ts, jpeg))

    def clear(self):
        self._frames.clear()

    def select(self, start: float, peak: float, end: float) -> list[bytes]:
        if not self._frames:
            return []
        selected = []
        used_timestamps = set()
        for target in (start, peak, end):
            ts, frame = min(self._frames, key=lambda item: abs(item[0] - target))
            if ts not in used_timestamps:
                selected.append(frame)
                used_timestamps.add(ts)
        return selected
