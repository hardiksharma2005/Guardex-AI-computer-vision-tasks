"""Per-object speed from track history.

Why a least-squares slope instead of (pos_now - pos_prev)? A detector's box
jitters by a few pixels each frame. A two-frame difference amplifies that jitter
(1 px error -> 1 px/frame = 3 cm/s at 30 fps, 0.1 cm/px). Fitting a line through
the last N positions averages the noise out, and it responds to real changes
(a belt stopping) within about N/2 frames.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class TrackSpeed:
    def __init__(self, window: int = 10):
        self.window = window
        self.hist: dict[int, deque] = {}

    def update(self, track_id: int, frame_idx: int, pos: float) -> None:
        self.hist.setdefault(track_id, deque(maxlen=self.window)).append((frame_idx, pos))

    def px_per_frame(self, track_id: int) -> float | None:
        h = self.hist.get(track_id)
        if not h or len(h) < 3:
            return None
        t = np.array([p[0] for p in h], dtype=float)
        x = np.array([p[1] for p in h], dtype=float)
        if np.ptp(t) == 0:
            return None
        slope = np.polyfit(t, x, 1)[0]
        return float(slope)

    def forget(self, track_id: int) -> None:
        self.hist.pop(track_id, None)
