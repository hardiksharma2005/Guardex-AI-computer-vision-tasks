"""Belt speed from sparse optical flow on the belt surface.

Idea: the belt itself has texture (weave, scratches, our tape marks). Track
corner points on it from one frame to the next with Lucas-Kanade optical flow;
the median displacement along the belt axis is how far the belt moved.

Design choices:
  * Objects are MASKED OUT. An object can slip, be pushed or be held, so its
    motion is not the belt's motion. Measuring the surface directly also means the
    belt speed works with zero objects on it, and is independent from object speed
    (which lets us detect slip).
  * Forward-backward check: track points prev->curr and back curr->prev; points
    that don't return to where they started are unreliable (glare, occlusion,
    a sudden light change) and are dropped.
  * Median, not mean: one bad point can't drag the estimate.
  * Rolling median over a few frames for a stable display, plus a STOPPED state
    below a small threshold so the manager sees 0, not 0.03.
  * Fallback: if the belt is fully covered (too few points), use the median
    speed of tracked objects and flag the value as an estimate.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class BeltSpeedEstimator:
    def __init__(self, cfg: dict, axis: int, direction: int):
        bs = cfg["belt_speed"]
        self.max_corners = bs["max_corners"]
        self.pad = bs["mask_pad_px"]
        self.min_points = bs["min_points"]
        self.hist: deque = deque(maxlen=bs["smooth_window"])
        # source: "flow" (default) measures the belt surface itself. "objects" is a per-installation
        # choice for belts with no trackable texture (plain white/rubber belts) or roller conveyors
        # (rollers spin in place, so their stripes never move in the image): there the only moving
        # thing is the product, so the belt speed is the median speed of the tracked objects.
        # Trade-off: in that mode the belt can't reveal slip of ALL objects at once, only an object
        # that deviates from the others (a jam or a slipping item).
        self.mode = bs.get("source", "flow")
        self.axis = axis
        self.direction = direction
        self.prev_gray = None
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.last_points = 0
        self.last_raw = 0.0  # unsmoothed px/frame of the latest frame (used for tracker prediction)
        self.source = "flow"

    def _mask(self, shape, boxes) -> np.ndarray:
        m = np.full(shape[:2], 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(m, (int(x1) - self.pad, int(y1) - self.pad),
                          (int(x2) + self.pad, int(y2) + self.pad), 0, -1)
        return m

    def update(self, gray: np.ndarray, boxes, object_px_per_frame: list[float] | None = None) -> float:
        """Returns smoothed belt displacement in px/frame along the belt direction (signed)."""
        raw = None
        if self.mode == "objects":
            if object_px_per_frame:
                raw = float(np.median(object_px_per_frame))
            self.source = "objects"
        elif self.prev_gray is not None:
            mask = self._mask(gray.shape, boxes)
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, self.max_corners, 0.01, 7, mask=mask)
            if p0 is not None and len(p0) >= self.min_points:
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk)
                p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk)
                fb_err = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
                good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.0)
                if good.sum() >= self.min_points:
                    d = (p1 - p0).reshape(-1, 2)[good][:, self.axis] * self.direction
                    raw = float(np.median(d))
                    self.source = "flow"
                self.last_points = int(good.sum())
            else:
                self.last_points = 0 if p0 is None else len(p0)
            if raw is None and object_px_per_frame:
                raw = float(np.median(object_px_per_frame))
                self.source = "objects"
        self.prev_gray = gray
        self.last_raw = raw if raw is not None else 0.0
        if raw is not None:
            self.hist.append(raw)
        return float(np.median(self.hist)) if self.hist else 0.0
