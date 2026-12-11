"""Ground-truth boxes for EVALUATION ONLY (never used by the detector).

Draw mode (interactive):
    python tools/annotate_gt.py draw --image data/images/main.jpg --classes apple orange
      - drag a box, press a number key for its class (1 = first class, ...), 'd' toggles
        'difficult' on the last box, 'u' undoes, 's' saves, 'q' quits.

Review mode (render boxes + grid for checking a draft):
    python tools/annotate_gt.py review --image data/images/main.jpg

Grid mode (coordinate grid to draft boxes by eye):
    python tools/annotate_gt.py grid --image data/images/main.jpg --step 50

Format (data/annotations/<stem>.json):
    {"image": ..., "objects": [{"cls": "apple", "box": [x, y, w, h], "difficult": false}, ...]}
'difficult' follows PASCAL VOC: an object too occluded to fairly require (e.g. a sliver peeking
between two fruits). Detecting it is neither rewarded nor punished.
"""
import argparse
import json
from pathlib import Path

import cv2

COL = {"apple": (40, 40, 230), "orange": (0, 150, 255)}


def ann_path(image):
    return Path("data/annotations") / f"{Path(image).stem}.json"


def load(image):
    p = ann_path(image)
    return json.loads(p.read_text())["objects"] if p.exists() else []


def save(image, objects):
    p = ann_path(image)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"image": image, "objects": objects}, indent=1))
    print(f"saved {len(objects)} objects -> {p}")


def render(img, objects, step=0):
    vis = img.copy()
    t = max(1, round(min(img.shape[:2]) / 300))
    fs = max(0.4, min(img.shape[:2]) / 900)
    if step:
        for x in range(0, img.shape[1], step):
            cv2.line(vis, (x, 0), (x, img.shape[0]), (255, 255, 0) if x % (step * 2) == 0 else (200, 200, 200), 1)
            cv2.putText(vis, str(x), (x + 2, 12 * t), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 0, 255), t)
        for y in range(0, img.shape[0], step):
            cv2.line(vis, (0, y), (img.shape[1], y), (255, 255, 0) if y % (step * 2) == 0 else (200, 200, 200), 1)
            cv2.putText(vis, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 0, 255), t)
    for i, o in enumerate(objects):
        x, y, w, h = o["box"]
        c = COL.get(o["cls"], (0, 200, 0))
        cv2.rectangle(vis, (x, y), (x + w, y + h), c, t + (0 if o.get("difficult") else 1),
                      cv2.LINE_4 if not o.get("difficult") else cv2.LINE_AA)
        tag = f"{i}:{o['cls'][0]}{'*' if o.get('difficult') else ''}"
        cv2.putText(vis, tag, (x + 3, y + int(18 * fs) + 3), cv2.FONT_HERSHEY_SIMPLEX, fs, c, t + 1)
    return vis


def draw_mode(image, classes):
    img = cv2.imread(image)
    objects = load(image)
    win = "annotate (drag box, then 1..9 = class, d = difficult, u = undo, s = save, q = quit)"
    while True:
        cv2.imshow(win, render(img, objects))
        box = cv2.selectROI(win, render(img, objects), showCrosshair=False)
        if box[2] and box[3]:
            print("class? " + ", ".join(f"{i + 1}={c}" for i, c in enumerate(classes)))
            k = cv2.waitKey(0) & 0xFF
            if ord("1") <= k < ord("1") + len(classes):
                objects.append({"cls": classes[k - ord("1")], "box": [int(v) for v in box], "difficult": False})
        k = cv2.waitKey(0) & 0xFF
        if k == ord("d") and objects:
            objects[-1]["difficult"] = not objects[-1]["difficult"]
        elif k == ord("u") and objects:
            objects.pop()
        elif k == ord("s"):
            save(image, objects)
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["draw", "review", "grid"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--classes", nargs="*", default=["apple", "orange"])
    ap.add_argument("--step", type=int, default=50)
    args = ap.parse_args()
    if args.mode == "draw":
        draw_mode(args.image, args.classes)
        return
    img = cv2.imread(args.image)
    objs = load(args.image) if args.mode == "review" else []
    out = Path("outputs/gt_review") / f"{Path(args.image).stem}_{args.mode}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), render(img, objs, step=args.step if args.mode == "grid" else 0))
    print(f"{len(objs)} objects -> {out}")


if __name__ == "__main__":
    main()
