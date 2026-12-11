"""DECIDE: is this region an instance, and of which class?

For each candidate region:
  1. distance to every class exemplar = w_color * colour distance + w_texture * texture distance
  2. best class = smallest distance
  3. accept only if
       - shape is plausible   (size within [min_area, max_area] x exemplar, solidity high enough)
       - absolute match       (best distance <= max_dist): it really looks like the exemplar
       - relative match       (best / second-best <= ratio): it looks clearly MORE like one class
                               than the other (Lowe's ratio test). Ambiguous regions are rejected
                               rather than guessed: a wrong label is worse than a missing one.
  4. confidence = 1 - best / second-best  (0 = coin flip, 1 = unambiguous)
  5. non-maximum suppression: overlapping accepted boxes keep the most confident one.
"""
import numpy as np

from .descriptors import bhattacharyya


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def overlap_small(a, b):
    """Intersection over the SMALLER box's area: 1.0 when one box lies entirely inside the other."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    small = min(aw * ah, bw * bh)
    return ix * iy / small if small > 0 else 0.0


def nms(dets, thr, contain_thr=None):
    """Greedy class-agnostic NMS: one physical object can only be one class.

    contain_thr: also drop a box that lies mostly INSIDE a more confident one. Plain IoU misses this
    case: a fragment (one half of an orange split by a hard shadow line) inside the full-orange box
    has a small IoU with it, yet it is the same object.
    """
    keep = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(iou(d["box"], k["box"]) < thr and
               (contain_thr is None or overlap_small(d["box"], k["box"]) < contain_thr) for k in keep):
            keep.append(d)
    return keep


def class_distances(desc, ex_descs, cfg):
    m = cfg["match"]
    out = []
    for ed in ex_descs:
        dc = bhattacharyya(desc["color"], ed["color"])
        dt = bhattacharyya(desc["texture"], ed["texture"]) if m["w_texture"] > 0 else 0.0
        out.append((m["w_color"] * dc + m["w_texture"] * dt) / (m["w_color"] + m["w_texture"]))
    return np.array(out)


def decide(region, desc, ex_descs, names, cfg):
    """Returns a detection dict; `accepted` False carries the `reason` (useful for debugging)."""
    m = cfg["match"]
    d = class_distances(desc, ex_descs, cfg)
    order = np.argsort(d)
    best, second = d[order[0]], (d[order[1]] if len(d) > 1 else 1.0)
    conf = float(1.0 - best / max(second, 1e-6))
    det = {"box": region["box"], "cls": names[order[0]], "dist": float(best), "conf": conf,
           "search_cls": names[region["cls"]], "dists": {n: round(float(v), 3) for n, v in zip(names, d)},
           "shape": desc["shape"], "accepted": False, "reason": ""}
    sh = desc["shape"]
    if not (m["min_area_ratio"] <= sh["area_ratio"] <= m["max_area_ratio"]):
        det["reason"] = f"size {sh['area_ratio']:.2f}x exemplar"
    elif sh["solidity"] < m["min_solidity"]:
        det["reason"] = f"solidity {sh['solidity']:.2f}"
    elif best > m["max_dist"]:
        det["reason"] = f"no class close enough ({best:.2f})"
    elif best / max(second, 1e-6) > m["ratio"]:
        det["reason"] = f"ambiguous ({best:.2f} vs {second:.2f})"
    else:
        det["accepted"] = True
    return det
