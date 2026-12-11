"""Detection metrics against hand-labelled ground truth.

Matching rule (the standard PASCAL VOC protocol):
  * a detection is a TRUE POSITIVE if it overlaps an unmatched GT box OF THE SAME CLASS with
    IoU >= 0.5; detections are matched in order of confidence, each GT at most once
  * otherwise it is a FALSE POSITIVE (a double detection of an already-matched object is also FP)
  * every unmatched GT box is a FALSE NEGATIVE (a miss)
  * 'difficult' GT (heavily occluded slivers): a detection on one is ignored (neither TP nor FP),
    and missing one is not a FN
Extra: a FP that sits on a GT of the OTHER class with IoU >= 0.5 is counted as a CONFUSION
(found the object, wrong label), which says something different from a FP on empty background.
"""
import json
from pathlib import Path

from .matcher import iou


def load_gt(image_path):
    p = Path("data/annotations") / f"{Path(image_path).stem}.json"
    return json.loads(p.read_text(encoding="utf-8-sig"))["objects"] if p.exists() else None


def match(dets, gt, classes, thr=0.5):
    per = {c: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0, "confused": 0, "ious": []} for c in classes}
    for g in gt:
        if not g.get("difficult") and g["cls"] in per:
            per[g["cls"]]["gt"] += 1
    used = [False] * len(gt)
    for d in sorted(dets, key=lambda d: -d.get("conf", 0)):
        c = d["cls"]
        best, bi = 0.0, -1
        for i, g in enumerate(gt):
            if used[i] or g["cls"] != c:
                continue
            o = iou(d["box"], g["box"])
            if o > best:
                best, bi = o, i
        if best >= thr:
            used[bi] = True
            if gt[bi].get("difficult"):
                continue                         # ignored: no reward, no penalty
            per[c]["tp"] += 1
            per[c]["pred"] += 1
            per[c]["ious"].append(best)
            continue
        # on a difficult object of the same class that was already used, or any difficult: ignore
        if any(g.get("difficult") and g["cls"] == c and iou(d["box"], g["box"]) >= thr for g in gt):
            continue
        per[c]["pred"] += 1
        per[c]["fp"] += 1
        if any(g["cls"] != c and not g.get("difficult") and iou(d["box"], g["box"]) >= thr for g in gt):
            per[c]["confused"] += 1
    for i, g in enumerate(gt):
        if not used[i] and not g.get("difficult") and g["cls"] in per:
            per[g["cls"]]["fn"] += 1
    return per


def summarize(per):
    """Add P, R, F1, mean IoU to each class entry and an 'all' row (micro-averaged)."""
    out = {}
    tot = {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0, "confused": 0, "ious": []}
    for c, s in per.items():
        out[c] = _prf(s)
        for k in tot:
            tot[k] = tot[k] + s[k]
    out["all"] = _prf(tot)
    return out


def _prf(s):
    tp, fp, fn = s["tp"], s["fp"], s["fn"]
    p = tp / (tp + fp) if tp + fp else 1.0 if not fn else 0.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    miou = sum(s["ious"]) / len(s["ious"]) if s["ious"] else float("nan")
    return {**{k: v for k, v in s.items() if k != "ious"}, "P": p, "R": r, "F1": f1, "mIoU": miou}


def add(a, b):
    """Sum two raw `match` results (for totals over several images)."""
    out = {}
    for c in set(a) | set(b):
        sa = a.get(c, {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0, "confused": 0, "ious": []})
        sb = b.get(c, {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0, "confused": 0, "ious": []})
        out[c] = {k: sa[k] + sb[k] for k in sa}
    return out
