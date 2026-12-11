"""Synthetic conveyor videos with exact ground truth.

Why build a simulator? On real footage, ground truth for speed is approximate
(stopwatch / marker timing). Here every number is known exactly per frame, and we
can stress the system with each hard case from the brief, one at a time:

  normal           steady belt, evenly spaced objects
  touching         uneven gaps, objects touching along AND across the belt
  stop_start       smooth slow-down, full stop, abrupt stop/restart
  lighting         dimming, lamp switched on (step), colour cast, walking shadow
  slip             some objects slide slower than the belt (belt != object speed)

Scale: 0.1 cm per pixel, 640x360 frame, 30 fps. The belt band is y=60..300;
above/below are static machine rails (that's why the config sets an ROI).

Outputs per scenario in data/sim/:
  <name>.mp4  <name>_gt_frames.csv  <name>_gt_objects.csv  <name>_gt_events.csv  <name>_meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, CM_PER_PX = 640, 360, 30, 0.1
BELT_Y0, BELT_Y1 = 60, 300
LINE_X = 320  # count line at the middle of the ROI (line_pos 0.5)
TEX_W = 4096

COLORS = [(40, 40, 210), (200, 90, 30), (40, 170, 40), (30, 200, 230), (20, 120, 240),
          (160, 50, 150), (30, 70, 120), (200, 200, 60)]  # BGR: red, blue, green, yellow, orange, purple, brown, teal


@dataclass
class Obj:
    id: int
    x: float
    y: float
    shape: str  # circle | rect
    size: int   # radius for circle, half-width for rect
    color: tuple
    slip: float = 1.0  # object speed = slip * belt speed
    counted: bool = False


def make_belt_texture(rng) -> np.ndarray:
    noise = rng.normal(0, 1, (BELT_Y1 - BELT_Y0, TEX_W)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.6)
    noise = noise / noise.std() * 14
    tex = np.clip(108 + noise, 0, 255)
    tex = np.dstack([tex, tex, tex * 1.04])
    for x in range(0, TEX_W, 100):  # white tape every 10 cm (texture + calibration ruler)
        tex[:, x:x + 3] = 178
    return np.clip(tex, 0, 255).astype(np.uint8)


def make_rails(rng) -> np.ndarray:
    frame = np.zeros((H, W, 3), np.uint8)
    frame[:] = (70, 72, 75)
    for y0, y1 in ((0, BELT_Y0), (BELT_Y1, H)):
        band = frame[y0:y1]
        band += rng.integers(0, 6, band.shape, dtype=np.uint8)
        for x in range(20, W, 80):  # bolts
            cy = (y0 + y1) // 2
            cv2.circle(frame, (x, cy), 5, (120, 122, 125), -1, cv2.LINE_AA)
    cv2.line(frame, (0, BELT_Y0), (W, BELT_Y0), (40, 40, 40), 2)
    cv2.line(frame, (0, BELT_Y1), (W, BELT_Y1), (40, 40, 40), 2)
    return frame


def belt_profile(name: str, t: float) -> float:
    """Belt speed in cm/s at time t."""
    if name == "stop_start":
        if t < 4: return 20.0
        if t < 5: return 20.0 * (5 - t)          # smooth ramp down
        if t < 8: return 0.0                      # stopped 3 s
        if t < 9: return 15.0 * (t - 8)           # ramp up
        if t < 13: return 15.0
        if t < 15.5: return 0.0                   # ABRUPT stop
        return 20.0                               # ABRUPT restart
    if name == "lighting":
        return 15.0
    if name == "slip":
        return 18.0
    if name == "touching":
        return 20.0 if t < 10 else 12.0           # also a speed change
    return 20.0


def lighting_gain(name: str, t: float, x: np.ndarray) -> np.ndarray:
    """Per-column, per-channel gain (1, W, 3)."""
    g = np.ones((1, W, 3), np.float32)
    if name != "lighting":
        return g
    if t < 5: base = 1.0
    elif t < 7: base = 1.0 - 0.45 * (t - 5) / 2      # dusk: dim to 0.55
    elif t < 10: base = 0.55
    elif t < 15: base = 1.3                          # lamp ON (step change)
    else: base = 1.0
    g *= base
    if t >= 10:  # warm colour cast from the lamp
        g[..., 2] *= 1.12
        g[..., 0] *= 0.9
    # a person walks past: soft shadow band sweeping across the belt
    sx = (t * 60) % (W + 300) - 150
    shadow = 1 - 0.45 * np.exp(-((x - sx) / 60.0) ** 2)
    g *= shadow[None, :, None]
    return g


def spawn_plan(name: str, rng, duration: float) -> list[tuple[float, list[dict]]]:
    """List of (t, [object specs]); several objects at one t = touching group.
    t is a nominal time: the object enters after t * 20 cm of belt has passed."""
    plan = []
    t = 0.3
    def one(y=None, **kw):
        return dict(y=y if y is not None else rng.uniform(BELT_Y0 + 45, BELT_Y1 - 45),
                    shape=kw.get("shape", rng.choice(["circle", "circle", "rect"])),
                    size=kw.get("size", int(rng.integers(17, 25))),
                    color=COLORS[int(rng.integers(len(COLORS)))], slip=kw.get("slip", 1.0))
    while t < duration - 4:
        if name == "touching":
            r = rng.random()
            if r < 0.3:  # touching along the belt (same y, adjacent x)
                s = int(rng.integers(18, 23)); y = rng.uniform(BELT_Y0 + 50, BELT_Y1 - 50)
                plan.append((t, [dict(one(y, shape="circle", size=s), dx=0),
                                 dict(one(y, shape="circle", size=s), dx=-2 * s)]))
            elif r < 0.55:  # touching across the belt (same x, adjacent y)
                s = int(rng.integers(18, 23)); y = rng.uniform(BELT_Y0 + 60, BELT_Y1 - 100)
                plan.append((t, [dict(one(y, shape="circle", size=s), dx=0),
                                 dict(one(y + 2 * s, shape="circle", size=s), dx=0)]))
            else:
                plan.append((t, [dict(one(), dx=0)]))
            t += rng.choice([0.4, 0.7, 1.2, 2.0, 3.0])   # uneven spacing
        elif name == "slip":
            # slipping objects get their own lane so faster ones pass beside them, not through them
            s = rng.choice([1.0, 1.0, 0.6, 0.4])
            y = rng.uniform(BELT_Y0 + 35, BELT_Y0 + 80) if s < 1 else rng.uniform(BELT_Y0 + 130, BELT_Y1 - 45)
            plan.append((t, [dict(one(y, slip=s), dx=0)]))
            t += 1.3
        else:
            plan.append((t, [dict(one(), dx=0)]))
            t += 1.0 if name != "lighting" else 1.2
    return plan


def draw_obj(img, o: Obj):
    x, y = int(round(o.x)), int(round(o.y))
    dark = tuple(int(c * 0.6) for c in o.color)
    if o.shape == "circle":
        cv2.circle(img, (x + 2, y + 3), o.size, (55, 55, 55), -1, cv2.LINE_AA)  # drop shadow
        cv2.circle(img, (x, y), o.size, dark, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), o.size - 3, o.color, -1, cv2.LINE_AA)
        cv2.circle(img, (x - o.size // 3, y - o.size // 3), max(2, o.size // 5), (235, 235, 235), -1, cv2.LINE_AA)
    else:
        hw, hh = o.size + 6, o.size - 4
        cv2.rectangle(img, (x - hw + 2, y - hh + 3), (x + hw + 2, y + hh + 3), (55, 55, 55), -1)
        cv2.rectangle(img, (x - hw, y - hh), (x + hw, y + hh), dark, -1)
        cv2.rectangle(img, (x - hw + 3, y - hh + 3), (x + hw - 3, y + hh - 3), o.color, -1)


def half_extent(o: Obj) -> int:
    return o.size if o.shape == "circle" else o.size + 6


def simulate(name: str, out_dir: Path, duration: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex, rails = make_belt_texture(rng), make_rails(rng)
    plan = spawn_plan(name, rng, duration)
    vw = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    f_fr = open(out_dir / f"{name}_gt_frames.csv", "w", newline="")
    f_ob = open(out_dir / f"{name}_gt_objects.csv", "w", newline="")
    f_ev = open(out_dir / f"{name}_gt_events.csv", "w", newline="")
    wfr, wob, wev = csv.writer(f_fr), csv.writer(f_ob), csv.writer(f_ev)
    wfr.writerow(["frame", "time_s", "belt_cm_s"])
    wob.writerow(["frame", "obj_id", "cx", "cy", "speed_cm_s", "x1", "y1", "x2", "y2"])
    wev.writerow(["frame", "time_s", "obj_id", "cy", "speed_cm_s"])

    xs = np.arange(W, dtype=np.float32)
    map_y = np.repeat(np.arange(BELT_Y1 - BELT_Y0, dtype=np.float32)[:, None], W, axis=1)
    offset, objs, next_id, total = 0.0, [], 1, 0
    n_frames = int(duration * FPS)
    for f in range(n_frames):
        t = f / FPS
        v_cm = belt_profile(name, t)
        step_px = v_cm / CM_PER_PX / FPS
        # objects enter by belt DISTANCE (plan time x 20 cm/s), so nothing enters while the belt is stopped
        while plan and plan[0][0] * 20.0 <= offset * CM_PER_PX + 1e-6:
            _, group = plan.pop(0)
            for g in group:
                o = Obj(next_id, -30 + g["dx"], g["y"], g["shape"], g["size"], g["color"], g["slip"])
                o.x -= half_extent(o)
                objs.append(o)
                next_id += 1

        frame = rails.copy()
        map_x = np.repeat((xs - offset)[None, :], BELT_Y1 - BELT_Y0, axis=0)
        frame[BELT_Y0:BELT_Y1] = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        for o in objs:
            draw_obj(frame, o)
        img = frame.astype(np.float32) * lighting_gain(name, t, xs)
        img += rng.normal(0, 2.5, img.shape).astype(np.float32)  # sensor noise
        vw.write(np.clip(img, 0, 255).astype(np.uint8))

        wfr.writerow([f, f"{t:.4f}", f"{v_cm:.4f}"])
        for o in objs:
            if -half_extent(o) < o.x < W + half_extent(o):
                hw = half_extent(o)
                hh = o.size if o.shape == "circle" else o.size - 4
                wob.writerow([f, o.id, f"{o.x:.2f}", f"{o.y:.2f}", f"{v_cm * o.slip:.4f}",
                              f"{max(0, o.x - hw):.1f}", f"{o.y - hh:.1f}", f"{min(W, o.x + hw):.1f}", f"{o.y + hh:.1f}"])

        # advance physics to the next frame; log line crossings at the frame they happen
        offset += step_px
        for o in objs:
            prev = o.x
            o.x += step_px * o.slip
            if not o.counted and prev < LINE_X <= o.x:
                o.counted = True
                total += 1
                wev.writerow([f + 1, f"{(f + 1) / FPS:.4f}", o.id, f"{o.y:.2f}",
                              f"{belt_profile(name, (f + 1) / FPS) * o.slip:.4f}"])
        objs = [o for o in objs if o.x - half_extent(o) < W + 5]

    vw.release()
    for fh in (f_fr, f_ob, f_ev):
        fh.close()
    meta = {"name": name, "fps": FPS, "cm_per_px": CM_PER_PX, "frames": n_frames, "line_x": LINE_X,
            "roi": [0, BELT_Y0, W, BELT_Y1 - BELT_Y0], "gt_count": total}
    (out_dir / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[sim] {name}: {n_frames} frames, {total} objects crossed the line")
    return meta


SCENARIOS = ["normal", "touching", "stop_start", "lighting", "slip"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="all", choices=SCENARIOS + ["all"])
    ap.add_argument("--out", default="data/sim")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    for i, s in enumerate(SCENARIOS if a.scenario == "all" else [a.scenario]):
        simulate(s, Path(a.out), a.duration, a.seed + i)


if __name__ == "__main__":
    main()
