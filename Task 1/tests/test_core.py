"""Unit tests for the logic that must be right regardless of the detector."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.belt_speed import BeltSpeedEstimator  # noqa: E402
from src.calibration import cm_per_px_from_points, px_per_frame_to_cm_s  # noqa: E402
from src.config import load_config  # noqa: E402
from src.counter import LineCounter  # noqa: E402
from src.speed import TrackSpeed  # noqa: E402
from src.tracker import BeltTracker  # noqa: E402

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")


# ---------- calibration
def test_calibration_scale():
    assert cm_per_px_from_points((0, 0), (100, 0), 10.0) == pytest.approx(0.1)
    assert cm_per_px_from_points((0, 0), (30, 40), 5.0) == pytest.approx(0.1)  # diagonal, 50 px


def test_calibration_rejects_same_point():
    with pytest.raises(ValueError):
        cm_per_px_from_points((5, 5), (5, 5), 10)


def test_speed_conversion():
    # 6.667 px/frame * 0.1 cm/px * 30 fps = 20 cm/s
    assert px_per_frame_to_cm_s(20 / 3, 0.1, 30) == pytest.approx(20.0)


# ---------- counter
def test_counts_once_on_crossing():
    c = LineCounter(100, direction=1, hysteresis_px=5)
    hits = [c.update(1, x) for x in range(50, 160, 5)]
    assert sum(hits) == 1 and c.count == 1


def test_no_double_count_when_jittering_on_line():
    """Belt stopped with an object sitting on the line: jitter must not count it repeatedly."""
    c = LineCounter(100, hysteresis_px=6)
    for x in [80, 90, 97, 103, 98, 104, 96, 102, 99, 101]:
        c.update(1, x)
    assert c.count == 0  # never left the dead band on the far side
    for x in [110, 95, 112, 90, 115]:  # big wobble across the line
        c.update(1, x)
    assert c.count == 1  # counted once, never again


def test_track_born_after_line_not_counted():
    c = LineCounter(100)
    for x in [130, 150, 170]:
        c.update(7, x)
    assert c.count == 0


def test_reverse_direction():
    c = LineCounter(100, direction=-1)
    for x in [200, 150, 120, 80, 50]:
        c.update(1, x)
    assert c.count == 1


def test_multiple_objects_counted_separately():
    c = LineCounter(100)
    for x in range(40, 180, 10):
        c.update(1, x)
        c.update(2, x - 30)  # a second object right behind (touching)
    assert c.count == 2


# ---------- per-object speed
def test_regression_speed_rejects_jitter():
    rng = np.random.default_rng(0)
    s = TrackSpeed(window=10)
    for f in range(10):
        s.update(1, f, 5.0 * f + rng.normal(0, 1.5))  # 5 px/frame + 1.5 px box jitter
    assert s.px_per_frame(1) == pytest.approx(5.0, abs=0.6)


def test_speed_needs_history():
    s = TrackSpeed()
    s.update(1, 0, 10.0)
    assert s.px_per_frame(1) is None


# ---------- tracker
def test_tracker_keeps_id_through_missed_frames():
    tr = BeltTracker(CFG, axis=0)
    box = [100, 100, 140, 140, 1.0]
    ids = set()
    for f in range(12):
        shift = 6.0
        b = [box[0] + 6 * f, box[1], box[2] + 6 * f, box[3], 1.0]
        dets = [] if f in (6, 7, 8) else [b]  # detector misses 3 frames (occlusion)
        for t in tr.update(dets, shift):
            ids.add(t.id)
    assert ids == {1}


def test_tracker_handles_sudden_stop():
    """Belt stops abruptly: prediction uses measured belt shift (0), so the ID survives."""
    tr = BeltTracker(CFG, axis=0)
    ids = set()
    x = 100.0
    for f in range(20):
        v = 8.0 if f < 10 else 0.0
        x += v
        for t in tr.update([[x, 50, x + 40, 90, 1.0]], v):
            ids.add(t.id)
    assert ids == {1}


def test_tracker_separates_touching_objects():
    tr = BeltTracker(CFG, axis=0)
    seen = set()
    for f in range(10):
        x = 100 + 5 * f
        out = tr.update([[x, 50, x + 40, 90, 1], [x + 40, 50, x + 80, 90, 1]], 5)
        seen |= {t.id for t in out}
    assert seen == {1, 2}


# ---------- belt speed (optical flow on a translated texture)
def test_belt_flow_measures_known_shift_and_ignores_objects():
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.normal(128, 40, (200, 900)).astype(np.float32), (0, 0), 1.5)
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    est = BeltSpeedEstimator(CFG, axis=0, direction=1)
    shift = 4  # px per frame
    v = 0.0
    for f in range(8):
        frame = tex[:, 200 - shift * f: 200 - shift * f + 500].copy()
        # a "stuck" object that does NOT move with the belt; it is masked out
        cv2.rectangle(frame, (240, 60), (300, 120), 255, -1)
        v = est.update(frame, [[240, 60, 300, 120]])
    assert v == pytest.approx(shift, abs=0.2)


def test_belt_stopped_reads_zero():
    rng = np.random.default_rng(2)
    img = np.clip(cv2.GaussianBlur(rng.normal(128, 40, (200, 400)).astype(np.float32), (0, 0), 1.5), 0, 255).astype(np.uint8)
    est = BeltSpeedEstimator(CFG, axis=0, direction=1)
    for _ in range(5):
        v = est.update(img, [])
    assert abs(v) < 0.05


def test_belt_objects_mode_ignores_static_texture():
    """Roller conveyor / plain belt: the visible texture is static, only products move.
    source=objects must report the products' median speed, not the static texture's 0."""
    rng = np.random.default_rng(3)
    img = np.clip(cv2.GaussianBlur(rng.normal(128, 40, (200, 400)).astype(np.float32), (0, 0), 1.5), 0, 255).astype(np.uint8)
    cfg = {**CFG, "belt_speed": {**CFG["belt_speed"], "source": "objects"}}
    est = BeltSpeedEstimator(cfg, axis=0, direction=1)
    for _ in range(5):
        v = est.update(img, [], [3.0, 3.2, 2.9, 9.0])  # one outlier (a slipping item)
    assert v == pytest.approx(3.1, abs=0.01)
    assert est.source == "objects"


# ---------- classical detector options
def _det(**opts):
    from src.detectors import ClassicalDetector
    cfg = {**CFG, "detector": {**CFG["detector"], "classical": {**CFG["detector"]["classical"], **opts}}}
    return ClassicalDetector(cfg)


def _scene(draw):
    img = np.full((200, 300, 3), (120, 120, 120), np.uint8)  # grey belt
    draw(img)
    return img


def test_detector_splits_touching_discs():
    img = _scene(lambda m: (cv2.circle(m, (120, 100), 30, (0, 0, 220), -1), cv2.circle(m, (178, 100), 30, (0, 0, 220), -1)))
    assert len(_det()(img)) == 2
    assert len(_det(split=False)(img)) == 1


def test_close_keeps_notched_object_whole():
    """A blue holder with white rails: the rails cut notches into the blob. A large closing fills
    them, so watershed does not cut one object in two."""
    def holder(m):
        cv2.rectangle(m, (100, 60), (170, 140), (200, 40, 20), -1)
        for x in (115, 135, 155):                       # white rails (close to belt brightness)
            cv2.rectangle(m, (x, 60), (x + 4, 115), (125, 125, 125), -1)
    img = _scene(holder)
    assert len(_det(close_ksize=15)(img)) == 1


def test_config_inheritance():
    sim = load_config(Path(__file__).resolve().parents[1] / "configs" / "sim.yaml")
    assert sim["roi"] == [0, 60, 640, 240]
    assert sim["tracker"]["max_age"] == CFG["tracker"]["max_age"]  # inherited
