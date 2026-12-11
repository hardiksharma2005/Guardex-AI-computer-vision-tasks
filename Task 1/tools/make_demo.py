"""Stitch annotated outputs into one demo video with a title card per scenario.

Usage:
  python tools/make_demo.py --inputs outputs/eval/classical --out demo.mp4
  python tools/make_demo.py --inputs outputs/real --order crackers cookies_mesh --out demo_real.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CAPTIONS = {
    "normal": "Steady belt, even spacing",
    "touching": "Touching objects + uneven gaps + speed change",
    "stop_start": "Belt slows, stops, abrupt stop/restart",
    "lighting": "Dimming, lamp switched on, colour cast, walking shadow",
    "slip": "Objects slipping (object speed != belt speed)",
    "crackers": "REAL footage: rows of 14 touching crackers, plain belt (belt speed from objects)",
    "cookies_mesh": "REAL footage: fast mesh belt, belt speed from surface optical flow",
}


def card(text: str, sub: str, size, frames: int):
    w, h = size
    img = np.full((h, w, 3), 25, np.uint8)
    cv2.putText(img, text, (30, h // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (30, h // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 1, cv2.LINE_AA)
    return [img] * frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="outputs/eval/classical")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--order", nargs="*", default=list(CAPTIONS))
    a = ap.parse_args()
    writer = None
    for name in a.order:
        p = Path(a.inputs) / name / "annotated.mp4"
        if not p.exists():
            print(f"skip {p}")
            continue
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if writer is None:
            writer_fps = fps
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        for f in card(name.replace("_", " ").upper(), CAPTIONS.get(name, ""), size, int(writer_fps * 1.5)):
            writer.write(f)
        out_fps = writer_fps
        n_out, i = 0, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, size)
            i += 1
            while n_out < i * out_fps / fps:  # resample by time: clips with other fps play at real speed
                writer.write(f)
                n_out += 1
    if writer:
        writer.release()
        print(f"[demo] -> {a.out}")


if __name__ == "__main__":
    main()
