"""Drawing: labelled boxes on the image, plus a count banner."""
import cv2

PALETTE = {"apple": (40, 40, 230), "orange": (0, 150, 255)}  # BGR
FALLBACK = [(230, 80, 40), (60, 180, 60), (200, 60, 200), (60, 200, 200)]


def color_for(name, names):
    return PALETTE.get(name, FALLBACK[names.index(name) % len(FALLBACK)] if name in names else (255, 255, 255))


def draw(img, dets, names, rejected=None):
    vis = img.copy()
    th = max(1, round(min(img.shape[:2]) / 300))
    fs = max(0.4, min(img.shape[:2]) / 900)
    for d in rejected or []:
        x, y, w, h = d["box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (160, 160, 160), 1)
    for i, d in enumerate(sorted(dets, key=lambda d: (d["cls"], d["box"][0])), 1):
        x, y, w, h = d["box"]
        c = color_for(d["cls"], names)
        cv2.rectangle(vis, (x, y), (x + w, y + h), c, th + 1)
        label = f"{d['cls']} {d['conf']:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        ty = y if y - tht - 6 < 0 else y - tht - 6
        cv2.rectangle(vis, (x, ty), (x + tw + 6, ty + tht + 6), c, -1)
        cv2.putText(vis, label, (x + 3, ty + tht + 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    counts = "  ".join(f"{n}: {sum(d['cls'] == n for d in dets)}" for n in names)
    (tw, tht), _ = cv2.getTextSize(counts, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, th + 1)
    cv2.rectangle(vis, (0, vis.shape[0] - tht - 14), (tw + 14, vis.shape[0]), (0, 0, 0), -1)
    cv2.putText(vis, counts, (7, vis.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, (255, 255, 255), th + 1)
    return vis
