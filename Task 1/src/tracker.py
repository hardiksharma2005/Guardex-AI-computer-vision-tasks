"""Belt-aware multi-object tracker.

Why not plain ByteTrack/SORT? They predict motion with a constant-velocity Kalman
filter. On a conveyor the motion is caused by the belt, and the belt can stop or
change speed suddenly; a constant-velocity prediction then overshoots and IDs can
break. We already measure the belt's displacement every frame, so we predict each
track by shifting its last box by that measured displacement. This also keeps a
briefly-missed object (occluded, detector blink) moving correctly for `max_age`
frames, so it is re-acquired with the SAME ID instead of being counted twice.

Matching per frame (greedy, fine for tens of objects):
  1. IoU between predicted track boxes and detections  (>= iou_match)
  2. leftovers: centroid distance                        (<= max_dist_px)
  3. unmatched detections start new tentative tracks; a track becomes
     "confirmed" after min_hits detections, which filters one-frame flicker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


@dataclass
class Track:
    id: int
    box: list
    hits: int = 1
    age: int = 0  # frames since last matched detection
    confirmed: bool = False


class BeltTracker:
    def __init__(self, cfg: dict, axis: int):
        t = cfg["tracker"]
        self.iou_match = t["iou_match"]
        self.max_dist = t["max_dist_px"]
        self.max_age = t["max_age"]
        self.min_hits = t["min_hits"]
        self.axis = axis
        self.tracks: list[Track] = []
        self.next_id = 1
        self.removed: list[int] = []

    def _predict(self, belt_shift_px: float) -> None:
        for tr in self.tracks:
            b = list(tr.box)
            b[self.axis] += belt_shift_px
            b[self.axis + 2] += belt_shift_px
            tr.box = b

    def update(self, dets: list, belt_shift_px: float) -> list[Track]:
        """dets: [[x1,y1,x2,y2,score]...]; belt_shift_px: signed image-axis displacement."""
        self._predict(belt_shift_px)
        unmatched_t = set(range(len(self.tracks)))
        unmatched_d = set(range(len(dets)))
        pairs = []

        if self.tracks and dets:
            m = np.array([[iou(t.box, d) for d in dets] for t in self.tracks])
            for ti, di in sorted(np.ndindex(m.shape), key=lambda ij: -m[ij]):
                if m[ti, di] < self.iou_match:
                    break
                if ti in unmatched_t and di in unmatched_d:
                    pairs.append((ti, di))
                    unmatched_t.discard(ti)
                    unmatched_d.discard(di)
            # second pass: centroid distance for fast movers / big jitter
            cand = []
            for ti in unmatched_t:
                for di in unmatched_d:
                    d = np.hypot(*np.subtract(center(self.tracks[ti].box), center(dets[di])))
                    if d <= self.max_dist:
                        cand.append((d, ti, di))
            for _, ti, di in sorted(cand):
                if ti in unmatched_t and di in unmatched_d:
                    pairs.append((ti, di))
                    unmatched_t.discard(ti)
                    unmatched_d.discard(di)

        for ti, di in pairs:
            tr = self.tracks[ti]
            tr.box = list(dets[di][:4])
            tr.hits += 1
            tr.age = 0
            if tr.hits >= self.min_hits:
                tr.confirmed = True
        for ti in unmatched_t:
            self.tracks[ti].age += 1
        for di in unmatched_d:
            self.tracks.append(Track(id=self.next_id, box=list(dets[di][:4]),
                                     confirmed=self.min_hits <= 1))
            self.next_id += 1

        alive = []
        self.removed = []
        for tr in self.tracks:
            (alive if tr.age <= self.max_age else self.removed).append(tr)
        self.removed = [t.id for t in self.removed]
        self.tracks = alive
        return [t for t in self.tracks if t.confirmed and t.age == 0]
