"""DESCRIBE: turn a region into numbers that can be compared with an exemplar.

Three independent cues, each cheap:
  colour  - Hue-Saturation histogram (same space as the search, but now over the whole region)
  texture - LBP histogram: orange peel is dimpled (many small bright/dark spots), apple skin is
            smooth with streaks. Colour alone confuses a red-orange apple with an orange.
  shape   - area relative to the exemplar, circularity, solidity. Used as a plausibility gate
            (is it the right size and blob-like?), NOT to tell the classes apart: apples and
            oranges are both round, and occlusion changes shape more than the class does.
"""
import cv2
import numpy as np

from .exemplar import hs_hist, smooth_hist, valid_pixel_mask, ellipse_mask

# 8 neighbours at radius 1, clockwise from top-left.
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _uniform_lut():
    """Map 256 LBP codes to 10 'uniform' bins (rotation-invariant uniform LBP, riu2).

    A code is 'uniform' if its circular bit string has <= 2 transitions (0->1 or 1->0): these are
    edges, spots, corners and flat areas. Uniform codes are binned by how many bits are set
    (0..8 -> 9 bins, which also makes them rotation-invariant); all others share bin 9.
    10 bins instead of 256: a stable histogram from a few thousand pixels, and rotation-invariant.
    """
    lut = np.zeros(256, np.uint8)
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[c] = sum(bits) if transitions <= 2 else 9
    return lut


_LUT = _uniform_lut()


def lbp_image(gray):
    """Uniform LBP code (0..9) per pixel. Pure NumPy shifts: 8 comparisons per pixel."""
    g = gray.astype(np.int16)
    p = np.pad(g, 1, mode="edge")
    h, w = g.shape
    code = np.zeros((h, w), np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        nb = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        code |= ((nb >= g).astype(np.uint8) << bit)
    return _LUT[code]


def lbp_hist(lbp, mask):
    h = np.bincount(lbp[mask > 0].ravel(), minlength=10).astype(np.float32)
    return h / h.sum() if h.sum() > 0 else h


def shape_features(mask, ex_area):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {"area_ratio": 0.0, "circularity": 0.0, "solidity": 0.0}
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perim = cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))
    return {
        "area_ratio": area / ex_area,                                   # 1.0 = same size as exemplar
        "circularity": 4 * np.pi * area / (perim * perim + 1e-6),      # 1.0 = perfect circle
        "solidity": area / (hull + 1e-6),                              # 1.0 = no dents
    }


def describe(hsv, lbp, mask, cfg, ex_area):
    """Descriptor of one region. Colour/texture are taken from the eroded region: boundary pixels
    mix object and neighbour/background colour."""
    k = cfg["describe"]["erode_ksize"]
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if cv2.countNonZero(inner) < 50:
        inner = mask
    col_mask = cv2.bitwise_and(inner, valid_pixel_mask(hsv, cfg))
    return {
        "color": smooth_hist(hs_hist(hsv, col_mask, cfg), cfg["exemplar"].get("hist_sigma", 0)),
        "texture": lbp_hist(lbp, inner),
        "shape": shape_features(mask, ex_area),
    }


def describe_exemplar(hsv, lbp, ex, cfg):
    """Exemplar descriptor from the same inner ellipse used for its colour model."""
    m = ellipse_mask(hsv.shape, ex.box, cfg["exemplar"]["inner"])
    return {"color": ex.hist, "texture": lbp_hist(lbp, m)}


def bhattacharyya(h1, h2):
    """Distance between two normalised histograms: 0 = identical, 1 = no overlap."""
    return float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))
