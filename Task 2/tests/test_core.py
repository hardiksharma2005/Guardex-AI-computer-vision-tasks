"""Unit tests on synthetic images, where the right answer is known exactly.

    pytest -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.descriptors import lbp_image  # noqa: E402
from src.evaluation import match, summarize  # noqa: E402
from src.exemplar import smooth_hist  # noqa: E402
from src.matcher import iou, nms, overlap_small  # noqa: E402
from src.pipeline import Detector  # noqa: E402
from src.preprocess import object_scale  # noqa: E402

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
RED, ORANGE = (40, 40, 200), (0, 140, 255)   # BGR


def scene(circles, size=(400, 600), seed=0):
    """White background + filled circles (cx, cy, r, colour), mild noise so histograms are not spikes."""
    img = np.full((*size, 3), 245, np.uint8)
    for cx, cy, r, c in circles:
        cv2.circle(img, (cx, cy), r, c, -1)
    noise = np.random.default_rng(seed).normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def write_exemplars(tmp_path, boxes):
    import json
    p = tmp_path / "ex.json"
    p.write_text(json.dumps({"exemplars": boxes}))
    return str(p)


# --------------------------------------------------------------------------- geometry
def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_overlap_small_detects_containment():
    big, small = (0, 0, 100, 100), (10, 10, 30, 30)
    assert iou(big, small) < 0.1                     # plain IoU misses it ...
    assert overlap_small(big, small) == pytest.approx(1.0)   # ... containment catches it


def test_nms_keeps_most_confident_and_drops_fragments():
    dets = [{"box": (0, 0, 100, 100), "conf": 0.9, "cls": "a"},
            {"box": (5, 5, 100, 100), "conf": 0.5, "cls": "b"},    # duplicate (IoU high)
            {"box": (10, 10, 30, 30), "conf": 0.6, "cls": "a"},    # fragment inside
            {"box": (300, 300, 50, 50), "conf": 0.4, "cls": "a"}]  # separate object
    kept = nms(dets, 0.5, contain_thr=0.7)
    assert [d["conf"] for d in kept] == [0.9, 0.4]


# --------------------------------------------------------------------------- colour model
def test_hist_smoothing_wraps_hue():
    """Red sits at both ends of OpenCV's hue axis: smoothing must spread bin 0 into the LAST bin."""
    h = np.zeros((30, 32), np.float32)
    h[0, 16] = 1.0
    s = smooth_hist(h, 1.0)
    assert s.sum() == pytest.approx(1.0, abs=1e-5)
    assert s[-1, 16] > 0.05 and s[1, 16] > 0.05
    assert s[-1, 16] == pytest.approx(s[1, 16], rel=1e-3)


def test_object_scale_never_upscales():
    assert object_scale([(0, 0, 20, 20)], CFG) == 1.0          # radius 10 < 32: keep
    assert object_scale([(0, 0, 640, 640)], CFG) == pytest.approx(32 / 320)


def test_lbp_flat_region_is_bin_8():
    """Flat area: every neighbour >= centre -> all 8 bits set -> uniform code with 8 ones."""
    codes = lbp_image(np.full((10, 10), 128, np.uint8))
    assert (codes == 8).all()


# --------------------------------------------------------------------------- end to end
def test_finds_and_labels_separate_objects(tmp_path):
    circles = [(80, 100, 45, RED), (220, 100, 45, RED), (380, 100, 45, RED),
               (80, 280, 45, ORANGE), (220, 280, 45, ORANGE), (380, 280, 45, ORANGE)]
    img = scene(circles)
    ex = write_exemplars(tmp_path, {"apple": [35, 55, 90, 90], "orange": [35, 235, 90, 90]})
    acc, _ = Detector(img, ex, CFG)(img)
    assert sorted(d["cls"] for d in acc) == ["apple"] * 3 + ["orange"] * 3


def test_touching_same_class_objects_are_split(tmp_path):
    """Two touching discs of the same colour form one blob; they must come out as two instances."""
    circles = [(150, 200, 60, RED), (262, 200, 60, RED), (480, 200, 60, ORANGE)]
    img = scene(circles)
    ex = write_exemplars(tmp_path, {"apple": [90, 140, 120, 120], "orange": [420, 140, 120, 120]})
    acc, _ = Detector(img, ex, CFG)(img)
    apples = sorted((d for d in acc if d["cls"] == "apple"), key=lambda d: d["box"][0])
    assert len(apples) == 2
    assert apples[0]["box"][0] + apples[0]["box"][2] < apples[1]["box"][0] + 20   # side by side, not merged


def test_touching_different_classes_are_separated_by_colour(tmp_path):
    circles = [(200, 200, 60, RED), (318, 200, 60, ORANGE)]
    img = scene(circles)
    ex = write_exemplars(tmp_path, {"apple": [140, 140, 120, 120], "orange": [258, 140, 120, 120]})
    acc, _ = Detector(img, ex, CFG)(img)
    assert sorted(d["cls"] for d in acc) == ["apple", "orange"]


def test_unrelated_colour_is_not_detected(tmp_path):
    """A blue disc of the right size must not be called an apple or an orange."""
    circles = [(120, 200, 60, RED), (300, 200, 60, ORANGE), (480, 200, 60, (200, 80, 20))]
    img = scene(circles)
    ex = write_exemplars(tmp_path, {"apple": [60, 140, 120, 120], "orange": [240, 140, 120, 120]})
    acc, _ = Detector(img, ex, CFG)(img)
    assert all(d["box"][0] < 400 for d in acc) and len(acc) == 2


def test_boxes_are_in_original_pixels(tmp_path):
    """Working scale is internal: returned boxes must match the input image's coordinates."""
    img = scene([(300, 300, 150, RED), (700, 300, 150, ORANGE)], size=(600, 900))
    ex = write_exemplars(tmp_path, {"apple": [150, 150, 300, 300], "orange": [550, 150, 300, 300]})
    acc, _ = Detector(img, ex, CFG)(img)
    apple = next(d for d in acc if d["cls"] == "apple")
    assert iou(apple["box"], (150, 150, 300, 300)) > 0.8


# --------------------------------------------------------------------------- evaluation protocol
def test_match_counts_tp_fp_fn_confusion_and_difficult():
    gt = [{"cls": "apple", "box": [0, 0, 10, 10]},
          {"cls": "orange", "box": [50, 0, 10, 10]},
          {"cls": "orange", "box": [100, 0, 10, 10]},
          {"cls": "apple", "box": [200, 0, 10, 10], "difficult": True}]
    dets = [{"cls": "apple", "box": (0, 0, 10, 10), "conf": 0.9},       # TP
            {"cls": "apple", "box": (50, 0, 10, 10), "conf": 0.8},      # FP + confusion (it is an orange)
            {"cls": "apple", "box": (200, 0, 10, 10), "conf": 0.7},     # on a difficult object: ignored
            {"cls": "orange", "box": (300, 0, 10, 10), "conf": 0.6}]    # FP on background
    s = summarize(match(dets, gt, ["apple", "orange"]))
    assert (s["apple"]["tp"], s["apple"]["fp"], s["apple"]["fn"], s["apple"]["confused"]) == (1, 1, 0, 1)
    assert (s["orange"]["tp"], s["orange"]["fp"], s["orange"]["fn"]) == (0, 1, 2)
    assert s["all"]["gt"] == 3                                          # difficult not counted
