"""Line-crossing counter.

Why line crossing and not "number of detections in the frame"? Each object is
visible in many frames, so counting detections over-counts massively. Instead each
tracked ID is counted exactly once, when it goes from the "before" side of a line
to the "after" side.

Robustness rules (these are what make it work on a real line):
  * hysteresis band: inside +-h px of the line a track's side never changes, so
    box jitter while the belt is stopped on the line can't trigger flips
  * each ID counts at most once, even if it wobbles back and forth
  * a track first seen already past the line is never counted (it entered from the
    side / was a re-ID after the line), which prevents double counts
"""
from __future__ import annotations

BEFORE, AFTER = -1, 1


class LineCounter:
    def __init__(self, line_pos_px: float, direction: int = 1, hysteresis_px: float = 6.0):
        self.line = line_pos_px
        self.direction = 1 if direction >= 0 else -1
        self.h = hysteresis_px
        self.side: dict[int, int] = {}
        self.counted: set[int] = set()
        self.count = 0

    def _side_of(self, pos: float) -> int | None:
        d = (pos - self.line) * self.direction  # >0 means downstream of the line
        if d < -self.h:
            return BEFORE
        if d > self.h:
            return AFTER
        return None  # inside the dead band: undecided

    def update(self, track_id: int, pos: float) -> bool:
        """Feed the position (along the belt axis) of a track. True if it was just counted."""
        new = self._side_of(pos)
        if new is None:
            return False
        old = self.side.get(track_id)
        self.side[track_id] = new
        if old == BEFORE and new == AFTER and track_id not in self.counted:
            self.counted.add(track_id)
            self.count += 1
            return True
        return False

    def forget(self, track_id: int) -> None:
        self.side.pop(track_id, None)
