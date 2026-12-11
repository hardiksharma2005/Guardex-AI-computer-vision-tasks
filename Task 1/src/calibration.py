"""Pixel -> real-world conversion.

Why: a speed in px/s means nothing to a plant manager. We put a ruler on the belt
(tape marks a known distance apart), measure that distance in pixels once, and
from then on every displacement is converted with a single scale factor.

Assumption (state it in the README): the camera looks roughly straight down, so
one scale is valid over the whole belt. A tilted camera needs a homography.
"""
from __future__ import annotations

import math


def cm_per_px_from_points(p1: tuple[float, float], p2: tuple[float, float], known_cm: float) -> float:
    dist_px = math.dist(p1, p2)
    if dist_px <= 0:
        raise ValueError("calibration points must be different")
    if known_cm <= 0:
        raise ValueError("known distance must be positive")
    return known_cm / dist_px


def px_per_frame_to_cm_s(px_per_frame: float, cm_per_px: float, fps: float) -> float:
    return px_per_frame * cm_per_px * fps
