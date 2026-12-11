"""Build a YOLO-format dataset.

Two modes:
  --from-sim DIR    auto-label frames of simulator videos using their exact GT boxes
                    (free labels; use videos made with DIFFERENT seeds from the test set,
                    otherwise the model is evaluated on frames it trained on = data leakage)
  --from-video FILE just extract every Nth frame to label by hand (Roboflow / CVAT),
                    which is what you do for the real phone recordings.

YOLO label format: one .txt per image, one line per object:
  <class> <cx> <cy> <w> <h>     (all normalised 0..1, class 0 = "object")

Usage:
  python tools/simulate_belt.py --out data/sim_train --seed 100 --duration 30
  python tools/make_yolo_dataset.py --from-sim data/sim_train --out data/yolo_sim
  python tools/make_yolo_dataset.py --from-video data/real/normal.mp4 --out data/to_label --every 15
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import pandas as pd


def from_sim(sim_dir: Path, out: Path, every: int, val_frac: float, seed: int):
    random.seed(seed)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for video in sorted(sim_dir.glob("*.mp4")):
        gt = pd.read_csv(sim_dir / f"{video.stem}_gt_objects.csv")
        by_f = {f: g for f, g in gt.groupby("frame")}
        cap = cv2.VideoCapture(str(video))
        f = -1
        while True:
            ok, img = cap.read()
            f += 1
            if not ok:
                break
            if f % every:
                continue
            H, W = img.shape[:2]
            split = "val" if random.random() < val_frac else "train"
            stem = f"{video.stem}_{f:05d}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img)
            lines = []
            for _, r in by_f.get(f, pd.DataFrame()).iterrows():
                x1, y1, x2, y2 = max(0, r.x1), max(0, r.y1), min(W, r.x2), min(H, r.y2)
                if x2 - x1 < 6:  # object barely in view: skip (too partial to label)
                    continue
                lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            n += 1
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: object\n")
    print(f"[dataset] {n} labelled images -> {out}/data.yaml")


def from_video(video: Path, out: Path, every: int):
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    f = n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % every == 0:
            cv2.imwrite(str(out / f"{video.stem}_{f:05d}.jpg"), img)
            n += 1
        f += 1
    print(f"[frames] {n} frames -> {out} (label them, export in YOLO format)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-sim", type=Path)
    ap.add_argument("--from-video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=6, help="take every Nth frame")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.from_sim:
        from_sim(a.from_sim, a.out, a.every, a.val, a.seed)
    elif a.from_video:
        from_video(a.from_video, a.out, a.every)
    else:
        ap.error("give --from-sim or --from-video")


if __name__ == "__main__":
    main()
