"""Save one picture per SEARCH stage so each step can be inspected and explained.

    python tools/debug_search.py --image data/images/main.jpg --exemplars data/exemplars/main.json
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.exemplar import build_exemplar, load_exemplar_boxes  # noqa: E402
from src.preprocess import object_scale, prepare  # noqa: E402
from src.proposals import propose  # noqa: E402

COLORS = [(0, 0, 255), (0, 165, 255), (255, 0, 0), (0, 200, 0)]  # BGR: apple red, orange, ...


def tile(imgs, labels, cols=3):
    h, w = imgs[0].shape[:2]
    out = []
    for im, lab in zip(imgs, labels):
        im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, (w, h)).copy()
        cv2.rectangle(im, (0, 0), (w, 22), (0, 0, 0), -1)
        cv2.putText(im, lab, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        out.append(im)
    while len(out) % cols:
        out.append(np.zeros_like(out[0]))
    rows = [np.hstack(out[i:i + cols]) for i in range(0, len(out), cols)]
    return np.vstack(rows)


def random_colors(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 255, (n + 1, 3), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="data/images/main.jpg")
    ap.add_argument("--exemplars", default="data/exemplars/main.json")
    ap.add_argument("--exemplar-image", default=None, help="image the exemplar boxes refer to (default: --image)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/debug")
    args = ap.parse_args()
    cfg = load_config(args.config)

    img = cv2.imread(args.image)
    s = object_scale(load_exemplar_boxes(args.exemplars, 1.0).values(), cfg)
    bgr, hsv, scale = prepare(img, cfg, s)
    ex_img_path = args.exemplar_image or args.image
    ex_bgr, ex_hsv, ex_scale = (bgr, hsv, scale) if ex_img_path == args.image else prepare(cv2.imread(ex_img_path), cfg, s)
    boxes = load_exemplar_boxes(args.exemplars, ex_scale)
    exemplars = [build_exemplar(n, ex_hsv, b, cfg) for n, b in boxes.items()]

    regions, dbg = propose(bgr, hsv, exemplars, cfg)          # warm-up (first call pays OpenCV init)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        propose(bgr, hsv, exemplars, cfg)
        times.append((time.perf_counter() - t0) * 1000)
    ms = float(np.median(times))

    names = [e.name for e in exemplars]
    panels, labels = [bgr], [f"1 input {bgr.shape[1]}x{bgr.shape[0]}"]
    for ci, n in enumerate(names):
        panels.append(cv2.applyColorMap(dbg["bp"][ci], cv2.COLORMAP_JET))
        labels.append(f"2 back-projection: {n}")
    lab_vis = np.zeros_like(bgr)
    for ci in range(len(names)):
        lab_vis[dbg["label"] == ci] = COLORS[ci % len(COLORS)]
    panels.append(lab_vis); labels.append("3 solid fg + neighbourhood class vote")
    for ci, n in enumerate(names):
        d = dbg["dist"][ci]
        dv = cv2.applyColorMap(cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        dv[dbg["seeds"][ci] > 0] = (0, 0, 255)
        panels.append(dv); labels.append(f"4 distance + seeds: {n}")
    inst_vis = bgr.copy() // 3
    for ci in range(len(names)):
        inst = dbg["inst"][ci]
        cols = random_colors(int(inst.max()), seed=ci)
        m = inst > 0
        inst_vis[m] = cols[inst[m]]
    for r in regions:
        x, y, w, h = r["box"]
        cv2.rectangle(inst_vis, (x, y), (x + w, y + h), COLORS[r["cls"] % len(COLORS)], 2)
    panels.append(inst_vis); labels.append(f"5 watershed instances: {len(regions)} regions")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"search_{Path(args.image).stem}.jpg"
    cv2.imwrite(str(path), tile(panels, labels))
    per_cls = {n: sum(r["cls"] == i for r in regions) for i, n in enumerate(names)}
    print(f"{args.image}: {per_cls}  search time {ms:.1f} ms  -> {path}")


if __name__ == "__main__":
    main()
