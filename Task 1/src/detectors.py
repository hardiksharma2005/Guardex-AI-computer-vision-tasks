"""Object detectors. All return a list of boxes [x1, y1, x2, y2, score].

Three backends, chosen in the config:

  yolo       Fine-tuned YOLO11n/YOLOv8n (Ultralytics). Main path for real footage:
             it learns what an object looks like, so it separates touching objects
             and ignores belt texture/shadows. Nano = ~3M params, real-time on CPU.

  classical  "Belt colour model" + watershed. No training needed; used on the
             synthetic videos and as a quick start on real footage.
             1. Estimate belt colour as the median Lab colour of the frame, every
                frame, so a light change shifts the reference with it.
             2. Pixels far from the belt colour = object.
             3. Morphological opening removes thin tape marks / noise.
             4. Distance transform + watershed splits touching blobs: two touching
                round objects form a "peanut" whose distance map has two peaks.

  mog2       Background subtraction. A NAIVE BASELINE kept to show why it fails
             here: it assumes a static background, but the belt surface moves, so
             belt texture becomes "foreground", and a stopped object melts into the
             background. Never use it for the real system.
"""
from __future__ import annotations

import cv2
import numpy as np


class ClassicalDetector:
    def __init__(self, cfg: dict):
        c = cfg["detector"]["classical"]
        self.thresh = c["color_thresh"]
        self.min_area = c["min_area"]
        self.split_ratio = c["split_ratio"]
        # Per-installation options (defaults = the original behaviour):
        #   close_ksize: bigger closing fills notches cut into an object by its own stripes
        #                (e.g. white rails on a blue product holder) so it stays one blob.
        #   split:       false on lines where objects are held apart (trays, holders): a
        #                notched blob would otherwise look like a "peanut" and be cut in two.
        self.split = c.get("split", True)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k = c.get("close_ksize", 7)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def foreground(self, bgr: np.ndarray) -> np.ndarray:
        lab8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        # LOCAL belt colour: big median filter on a 1/4-size image. Objects are much smaller
        # than the window, so the median is "the belt around this pixel" - this follows
        # shadows and light gradients, where one global belt colour would not.
        small = cv2.resize(lab8, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        belt = cv2.resize(cv2.medianBlur(small, 31), (lab8.shape[1], lab8.shape[0]),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32)
        diff = lab8.astype(np.float32) - belt
        diff[..., 0] *= 0.5  # lightness matters less than colour (shadows change L)
        dist = np.sqrt((diff ** 2).sum(axis=2))
        fg = (dist > self.thresh).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        return fg

    def __call__(self, bgr: np.ndarray) -> list[list[float]]:
        fg = self.foreground(bgr)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        boxes = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.min_area:
                continue
            x, y, w, h = stats[i, :4]
            if not self.split:
                boxes.append([x, y, x + w, y + h, 1.0])
                continue
            blob = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            boxes.extend([[bx + x, by + y, bx2 + x, by2 + y, 1.0]
                          for bx, by, bx2, by2 in self._split(blob)])
        return boxes

    def _split(self, blob: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Watershed split of one connected blob into touching objects."""
        h, w = blob.shape
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        peaks = (dist > self.split_ratio * dist.max()).astype(np.uint8)
        n, markers = cv2.connectedComponents(peaks)
        if n <= 2:  # background + one peak region -> single object
            return [(0, 0, w, h)]
        markers = markers + 1
        markers[(blob == 1) & (peaks == 0)] = 0  # unknown region, to be flooded
        markers[blob == 0] = 1  # background label
        rgb = cv2.cvtColor((blob * 255), cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(rgb, markers.astype(np.int32))
        out = []
        for lbl in range(2, n + 1):
            ys, xs = np.where(markers == lbl)
            if len(xs) * 1.0 < self.min_area * 0.5:
                continue
            out.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        return out or [(0, 0, w, h)]


class MOG2Detector:
    def __init__(self, cfg: dict):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)
        self.min_area = cfg["detector"]["classical"]["min_area"]
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def __call__(self, bgr):
        fg = self.bg.apply(bgr)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k)
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        return [[x, y, x + w, y + h, 1.0] for x, y, w, h, a in stats[1:] if a >= self.min_area]


class YoloDetector:
    def __init__(self, cfg: dict):
        from ultralytics import YOLO  # imported lazily: classical mode needs no torch

        d = cfg["detector"]
        self.model = YOLO(d["yolo_weights"])
        self.conf = d["conf"]
        self.imgsz = d["imgsz"]

    def __call__(self, bgr):
        r = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        return [[*b, float(c)] for b, c in zip(xyxy, conf)]


def build_detector(cfg: dict):
    backend = cfg["detector"]["backend"]
    return {"classical": ClassicalDetector, "mog2": MOG2Detector, "yolo": YoloDetector}[backend](cfg)
