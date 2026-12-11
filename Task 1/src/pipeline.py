"""Real-time conveyor monitor: object count, per-object speed, belt speed.

Per frame:
  resize -> crop belt ROI
  detect objects            (detectors.py)
  belt speed (masked flow)  (belt_speed.py)   <- objects masked out
  track IDs                 (tracker.py)      <- predicted with belt shift
  per-object speed          (speed.py)
  count line crossings      (counter.py)
  overlay + CSV logs

Usage:
  python -m src.pipeline --video data/sim/normal.mp4
  python -m src.pipeline --video 0 --show            # webcam, live
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .belt_speed import BeltSpeedEstimator
from .calibration import px_per_frame_to_cm_s
from .config import axis_index, load_config
from .counter import LineCounter
from .detectors import build_detector
from .speed import TrackSpeed
from .tracker import center, BeltTracker

GREEN, RED, ORANGE, WHITE, CYAN = (60, 200, 60), (40, 40, 230), (0, 150, 255), (255, 255, 255), (230, 200, 0)


class ConveyorMonitor:
    def __init__(self, cfg: dict, fps: float):
        self.cfg = cfg
        self.fps = fps
        self.axis = axis_index(cfg)
        self.dir = 1 if cfg["belt"]["direction"] >= 0 else -1
        self.cm_per_px = cfg["calibration"]["cm_per_px"]
        self.detector = build_detector(cfg)
        self.belt = BeltSpeedEstimator(cfg, self.axis, self.dir)
        self.tracker = BeltTracker(cfg, self.axis)
        self.speed = TrackSpeed(cfg["speed"]["window"])
        self.clahe = cv2.createCLAHE(2.0, (8, 8)) if cfg["preprocess"]["clahe"] else None
        self.counter = None  # built on first frame (needs ROI size)
        self.frame_idx = 0

    def to_cm_s(self, px_per_frame: float) -> float:
        return px_per_frame_to_cm_s(px_per_frame, self.cm_per_px, self.fps)

    def step(self, roi: np.ndarray) -> dict:
        if self.counter is None:
            length = roi.shape[1 - self.axis]  # x axis -> width, y axis -> height
            self.counter = LineCounter(self.cfg["counting"]["line_pos"] * length, self.dir,
                                       self.cfg["counting"]["hysteresis_px"])
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)

        dets = self.detector(roi)
        obj_v = [v for t in self.tracker.tracks if (v := self.speed.px_per_frame(t.id)) is not None]
        belt_px = self.belt.update(gray, [d[:4] for d in dets], [v * self.dir for v in obj_v])
        tracks = self.tracker.update(dets, self.belt.last_raw * self.dir)

        objects, events = [], []
        for tr in tracks:
            pos = center(tr.box)[self.axis]
            self.speed.update(tr.id, self.frame_idx, pos)
            v = self.speed.px_per_frame(tr.id)
            v_cm = self.to_cm_s(v * self.dir) if v is not None else None
            crossed = self.counter.update(tr.id, pos)
            objects.append({"id": tr.id, "box": tr.box, "speed": v_cm})
            if crossed:
                events.append({"id": tr.id, "speed": v_cm, "box": tr.box})
        for tid in self.tracker.removed:
            self.speed.forget(tid)
            self.counter.forget(tid)

        belt_cm = self.to_cm_s(belt_px)
        stopped = abs(belt_cm) < self.cfg["belt_speed"]["stop_thresh_cm_s"]
        out = {"frame": self.frame_idx, "count": self.counter.count, "belt_cm_s": 0.0 if stopped else belt_cm,
               "belt_state": "STOPPED" if stopped else "RUNNING", "belt_source": self.belt.source,
               "objects": objects, "events": events}
        self.frame_idx += 1
        return out


def draw(frame, roi_xy, state, cfg, axis, proc_fps):
    ox, oy = roi_xy
    h, w = frame.shape[:2]
    rw, rh = state["roi_wh"]
    cv2.rectangle(frame, (ox, oy), (ox + rw, oy + rh), CYAN, 1)
    if axis == 0:
        lx = ox + int(cfg["counting"]["line_pos"] * rw)
        cv2.line(frame, (lx, oy), (lx, oy + rh), ORANGE, 2)
    else:
        ly = oy + int(cfg["counting"]["line_pos"] * rh)
        cv2.line(frame, (ox, ly), (ox + rw, ly), ORANGE, 2)

    belt = state["belt_cm_s"]
    for o in state["objects"]:
        x1, y1, x2, y2 = [int(v) for v in o["box"]]
        sp = o["speed"]
        slip = sp is not None and abs(belt) > 1.0 and abs(sp - belt) > 0.3 * abs(belt)
        col = ORANGE if slip else GREEN
        cv2.rectangle(frame, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), col, 2)
        label = f"#{o['id']} " + (f"{sp:.1f} cm/s" if sp is not None else "...") + (" SLIP" if slip else "")
        cv2.putText(frame, label, (x1 + ox, max(12, y1 + oy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (w, 34), (20, 20, 20), -1)
    stopped = state["belt_state"] == "STOPPED"
    belt_txt = "BELT: STOPPED" if stopped else f"BELT: {belt:.1f} cm/s"
    if state["belt_source"] == "objects" and not stopped:
        belt_txt += " (est.)"
    cv2.putText(frame, f"COUNT: {state['count']}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, belt_txt, (170, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, RED if stopped else GREEN, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{proc_fps:.0f} FPS", (w - 90, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return frame


def run(video: str, cfg: dict, out_dir: Path, show: bool = False, max_frames: int | None = None) -> dict:
    src = int(video) if video.isdigit() else video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_dir.mkdir(parents=True, exist_ok=True)
    mon = ConveyorMonitor(cfg, fps)
    writer = None
    f_frames = open(out_dir / "frames.csv", "w", newline="")
    f_events = open(out_dir / "events.csv", "w", newline="")
    f_objs = open(out_dir / "objects.csv", "w", newline="")
    wf, we, wo = csv.writer(f_frames), csv.writer(f_events), csv.writer(f_objs)
    wf.writerow(["frame", "time_s", "belt_cm_s", "belt_state", "belt_source", "count", "n_objects", "proc_ms"])
    we.writerow(["frame", "time_s", "track_id", "cx", "cy", "speed_cm_s", "belt_cm_s", "count"])
    wo.writerow(["frame", "track_id", "cx", "cy", "speed_cm_s"])
    proc_times = []
    rw_target = cfg["video"]["resize_width"]

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and mon.frame_idx >= max_frames):
            break
        t0 = time.perf_counter()
        if frame.shape[1] != rw_target:
            frame = cv2.resize(frame, (rw_target, int(frame.shape[0] * rw_target / frame.shape[1])))
        x, y, w, h = cfg["roi"] or (0, 0, frame.shape[1], frame.shape[0])
        roi = frame[y:y + h, x:x + w]
        st = mon.step(roi)
        dt = time.perf_counter() - t0
        proc_times.append(dt)
        st["roi_wh"] = (w, h)
        fi, ts = st["frame"], st["frame"] / fps
        wf.writerow([fi, f"{ts:.3f}", f"{st['belt_cm_s']:.3f}", st["belt_state"], st["belt_source"],
                     st["count"], len(st["objects"]), f"{dt * 1000:.2f}"])
        for e in st["events"]:
            ecx, ecy = center(e["box"])
            we.writerow([fi, f"{ts:.3f}", e["id"], f"{ecx + x:.1f}", f"{ecy + y:.1f}", "" if e["speed"] is None else f"{e['speed']:.3f}",
                         f"{st['belt_cm_s']:.3f}", st["count"]])
        for o in st["objects"]:
            cx, cy = center(o["box"])
            wo.writerow([fi, o["id"], f"{cx + x:.1f}", f"{cy + y:.1f}",
                         "" if o["speed"] is None else f"{o['speed']:.3f}"])

        proc_fps = 1.0 / max(1e-6, np.mean(proc_times[-30:]))
        vis = draw(frame, (x, y), st, cfg, mon.axis, proc_fps)
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        if show:
            cv2.imshow("conveyor monitor", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    for f in (f_frames, f_events, f_objs):
        f.close()
    if show:
        cv2.destroyAllWindows()
    summary = {"frames": mon.frame_idx, "count": mon.counter.count if mon.counter else 0,
               "mean_proc_ms": 1000 * float(np.mean(proc_times)) if proc_times else 0.0,
               "proc_fps": 1.0 / float(np.mean(proc_times)) if proc_times else 0.0}
    print(f"[done] {video}: frames={summary['frames']} count={summary['count']} "
          f"avg {summary['mean_proc_ms']:.1f} ms/frame ({summary['proc_fps']:.0f} FPS) -> {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video path, or camera index like 0")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None, help="output folder (default outputs/<video name>)")
    ap.add_argument("--backend", choices=["classical", "yolo", "mog2"], help="override detector backend")
    ap.add_argument("--show", action="store_true", help="display live window (q to quit)")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.backend:
        cfg["detector"]["backend"] = a.backend
    out = Path(a.out) if a.out else Path("outputs") / (Path(a.video).stem if not a.video.isdigit() else "camera")
    run(a.video, cfg, out, a.show, a.max_frames)


if __name__ == "__main__":
    main()
