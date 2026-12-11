"""Build a class model from ONE example box: a Hue-Saturation colour histogram + reference size."""
from dataclasses import dataclass
import json

import cv2
import numpy as np


@dataclass
class Exemplar:
    name: str
    box: tuple            # (x, y, w, h) in working-image pixels
    hist: np.ndarray      # normalised H-S histogram, float32, shape (h_bins, s_bins)
    area: float           # reference object area in px (ellipse inscribed in the box)
    radius: float         # reference radius in px (half the smaller box side)


def valid_pixel_mask(hsv, cfg):
    """Pixels whose hue is trustworthy: saturated enough and not too dark."""
    e = cfg["exemplar"]
    lo = np.array([0, e["min_s"], e["min_v"]], np.uint8)
    hi = np.array([179, 255, 255], np.uint8)
    return cv2.inRange(hsv, lo, hi)


def ellipse_mask(shape, box, inner):
    x, y, w, h = box
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(x + w / 2), int(y + h / 2)), (max(1, int(w * inner)), max(1, int(h * inner))),
                0, 0, 360, 255, -1)
    return m


def hs_hist(hsv, mask, cfg):
    """2D Hue x Saturation histogram, L1-normalised so it is a probability distribution."""
    e = cfg["exemplar"]
    hist = cv2.calcHist([hsv], [0, 1], mask, [e["h_bins"], e["s_bins"]], [0, 180, 0, 256])
    total = hist.sum()
    return hist / total if total > 0 else hist


def smooth_hist(hist, sigma):
    """Blur the histogram so colours NEAR the exemplar's colours also get credit.

    One exemplar only shows part of its class's colour range (one side is lit, one is in shade).
    Without smoothing, an unseen-but-adjacent bin scores 0. Hue is circular (bin 0 sits next to
    the last bin: red wraps around), so we pad the hue axis with wrap-around before blurring.
    """
    if not sigma or sigma <= 0:
        return hist
    pad = int(np.ceil(3 * sigma))
    padded = np.vstack([hist[-pad:], hist, hist[:pad]])           # circular hue padding
    k = 2 * pad + 1
    blurred = cv2.GaussianBlur(padded, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
    out = blurred[pad:-pad]
    return out / out.sum() if out.sum() > 0 else out


def build_exemplar(name, hsv, box, cfg):
    mask = ellipse_mask(hsv.shape, box, cfg["exemplar"]["inner"])
    mask = cv2.bitwise_and(mask, valid_pixel_mask(hsv, cfg))
    hist = smooth_hist(hs_hist(hsv, mask, cfg), cfg["exemplar"].get("hist_sigma", 0))
    x, y, w, h = box
    return Exemplar(name=name, box=tuple(box), hist=hist,
                    area=float(np.pi * w * h / 4.0), radius=min(w, h) / 2.0)


def load_exemplar_boxes(path, scale=1.0):
    """Read {name: [x,y,w,h]} from JSON (original pixels) and rescale to working pixels."""
    data = json.loads(open(path, encoding="utf-8-sig").read())
    return {k: tuple(int(round(v * scale)) for v in b) for k, b in data["exemplars"].items()}
