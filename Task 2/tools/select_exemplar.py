"""Pick ONE example box per class: the only supervision the system gets.

Interactive (operator draws a box per class):
    python tools/select_exemplar.py --image data/images/main.jpg --classes apple orange

Non-interactive (boxes given as x,y,w,h in original pixels):
    python tools/select_exemplar.py --image data/images/main.jpg \
        --box apple=108,190,148,148 --box orange=512,162,146,150

Writes data/exemplars/<image-stem>.json and a preview image showing each box and
the inner ellipse that colour is sampled from (the box corners usually contain
background or a neighbouring fruit, so only the central ellipse is trusted).
"""
import argparse
import json
from pathlib import Path

import cv2

INNER = 0.35  # semi-axis of the sampling ellipse as a fraction of box size (must match src.exemplar)


def draw_preview(img, boxes):
    vis = img.copy()
    for name, (x, y, w, h) in boxes.items():
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.ellipse(vis, (x + w // 2, y + h // 2), (int(w * INNER), int(h * INNER)),
                    0, 0, 360, (255, 0, 255), 2)
        cv2.putText(vis, name, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--classes", nargs="*", default=[])
    ap.add_argument("--box", action="append", default=[], help="name=x,y,w,h")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")

    boxes = {}
    for spec in args.box:
        name, vals = spec.split("=")
        boxes[name] = [int(v) for v in vals.split(",")]
    for name in args.classes:
        if name in boxes:
            continue
        print(f"Draw a box around ONE {name}, then press ENTER/SPACE.")
        x, y, w, h = cv2.selectROI(f"exemplar: {name}", img, showCrosshair=True)
        cv2.destroyAllWindows()
        if w == 0 or h == 0:
            raise SystemExit("empty box")
        boxes[name] = [int(x), int(y), int(w), int(h)]

    if not boxes:
        raise SystemExit("give --classes (interactive) or --box name=x,y,w,h")

    out = Path(args.out or f"data/exemplars/{Path(args.image).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"image": args.image, "exemplars": boxes}, indent=2))
    prev = Path("outputs/debug") / f"exemplars_{Path(args.image).stem}.jpg"
    prev.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(prev), draw_preview(img, boxes))
    print(f"saved {out}  (preview: {prev})")


if __name__ == "__main__":
    main()
