"""SEARCH: where in the image could an instance be?

1. Back-project each class's colour histogram: every pixel gets a score 0..255 for
   "how common is my colour inside the exemplar" (one table lookup per pixel).
2. Pixel-wise competition: a pixel belongs to the class with the higher score, if that
   score is high enough. This separates an apple touching an orange by colour.
3. Per class mask: morphology cleans it up, then watershed splits touching fruit of the
   same class (colour cannot separate two apples, but shape can).
"""
import cv2
import numpy as np

from .exemplar import valid_pixel_mask


def scene_hist(hsv, cfg):
    """H-S histogram of the whole scene (valid pixels only), smoothed like the exemplars."""
    from .exemplar import hs_hist, smooth_hist
    return smooth_hist(hs_hist(hsv, valid_pixel_mask(hsv, cfg), cfg), cfg["exemplar"].get("hist_sigma", 0))


def ratio_hist(obj_hist, img_hist, eps=1e-4):
    """Swain & Ballard ratio histogram: P(colour | object) / P(colour | scene), scaled to max 1.

    Plain back-projection asks "does this colour appear in the exemplar?". The ratio asks "is this
    colour SPECIAL to the exemplar, compared with the whole scene?". A colour that is everywhere
    (a warm-lit wicker basket, a red tablecloth) is down-weighted even if the exemplar contains
    some of it, while the object's distinctive colours keep a high score. No background labels needed.
    """
    r = obj_hist / (img_hist + eps)
    return r / r.max() if r.max() > 0 else r


def backproject(hsv, ex, cfg, img_hist=None):
    """Return an 8-bit score map: high where the pixel's (H,S) is frequent in the exemplar."""
    hist = ex.hist.astype(np.float32).copy()
    if img_hist is not None:
        hist = ratio_hist(hist, img_hist).astype(np.float32)
    if hist.max() > 0:
        hist *= 255.0 / hist.max()   # most typical exemplar colour -> 255
    bp = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)
    # Grey/dark pixels carry no reliable hue (white background, highlights, shadows): zero them.
    bp = cv2.bitwise_and(bp, valid_pixel_mask(hsv, cfg))
    d = cfg["search"]["smooth_disc"]
    if d and d > 1:
        # Disc averaging: a fruit is a large region of mostly-matching pixels, so average the
        # evidence over a neighbourhood. Isolated matching pixels on the background fade out.
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)).astype(np.float32)
        bp = cv2.filter2D(bp, -1, disc / disc.sum())
    return bp


def class_label_map(bps, min_prob):
    """bps: list of score maps. Returns int map: class index, or -1 for background."""
    stack = np.stack(bps, 0)
    label = stack.argmax(0).astype(np.int32)
    label[stack.max(0) < min_prob] = -1
    return label


def _kernel(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def clean_mask(mask, cfg):
    s = cfg["search"]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(s["open_ksize"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(s["close_ksize"]))
    # Fill interior holes (stems, highlights that the close could not bridge): an object is solid.
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    return filled


def find_seeds(mask, radius, cfg):
    """Watershed seeds = peaks of the distance transform, scaled by the exemplar's size.

    The distance transform gives each foreground pixel its distance to the nearest edge, so the
    centre of every round object is a peak of height ~ its radius. Two touching fruits give two
    peaks with a saddle between them. Using the exemplar radius (not the image's max distance)
    makes the rule independent of how many objects are in the image.
    """
    s = cfg["search"]
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    win = max(3, int(s["peak_window"] * radius) | 1)
    # Square kernel on purpose: OpenCV dilates with a rectangle in O(1) per pixel (separable
    # running max), while an elliptical kernel costs O(k^2). With k~110 px the disc took 126 ms,
    # the rectangle takes ~1 ms. For "is this the highest point nearby" a square is just as good.
    local_max = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_RECT, (win, win)))
    peaks = ((dist >= local_max - 1e-3) & (dist > s["peak_frac"] * radius)).astype(np.uint8) * 255
    # A flat-topped peak gives a small plateau of pixels: merge each plateau into one seed.
    peaks = cv2.dilate(peaks, _kernel(3))
    n, seeds = cv2.connectedComponents(peaks)
    return dist, seeds, n - 1


def split_instances(bgr, mask, radius, cfg):
    """Split each connected blob of one class into instances.

    Per blob: 0 seeds (too thin for a peak, e.g. a mostly hidden fruit) -> keep the blob whole, and
    let DECIDE judge it. 1 seed -> one instance, no watershed needed. 2+ seeds -> watershed on the
    image colour gradient inside the blob's bounding box, seeds only.

    Two bugs we hit on the way and why the design is like this:
    * A background marker touches every object's edge and floods inward, stealing half of each
      fruit. So: no background marker; we clip to the blob afterwards instead.
    * Without a background marker, a seed run on the full image also floods into OTHER blobs.
      So: watershed runs per blob, and only that blob's seeds compete.
    """
    dist, seeds, _ = find_seeds(mask, radius, cfg)
    labels = np.zeros(mask.shape, np.int32)
    next_id = 1
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n_cc):
        x, y, w, h = stats[i, :4]
        comp = cc[y:y + h, x:x + w] == i
        blob_seeds = np.unique(seeds[y:y + h, x:x + w][comp])
        blob_seeds = blob_seeds[blob_seeds > 0]
        if len(blob_seeds) <= 1:
            labels[y:y + h, x:x + w][comp] = next_id
            next_id += 1
            continue
        markers = np.zeros((h, w), np.int32)
        for k, sid in enumerate(blob_seeds, start=1):
            markers[(seeds[y:y + h, x:x + w] == sid) & comp] = k
        markers = cv2.watershed(np.ascontiguousarray(bgr[y:y + h, x:x + w]), markers)
        for k in range(1, len(blob_seeds) + 1):
            labels[y:y + h, x:x + w][comp & (markers == k)] = next_id
            next_id += 1
    return labels, {"dist": dist, "seeds": seeds}


def foreground_and_labels(bps, cfg):
    """Two separate questions, answered separately:

    1. "Is this pixel ANY of the objects?"  fg = best class score >= min_prob, then cleaned and
       hole-filled ONCE for all classes. Highlights and stems (no usable hue) end up inside a solid
       object instead of punching holes in it.
    2. "WHICH class is it?"  argmax of the class scores after a wider box blur: each pixel takes the
       majority vote of its neighbourhood, so a white highlight on an apple is labelled apple.

    Doing the per-class threshold directly (our first version) left the apple masks full of holes,
    which flattened the distance-transform peaks and lost seeds.
    """
    s = cfg["search"]
    fg = (np.max(np.stack(bps, 0), 0) >= s["min_prob"]).astype(np.uint8) * 255
    fg = clean_mask(fg, cfg)
    k = s["vote_ksize"]
    # Running argmax with in-place compares: ~10x faster than np.argmax over a stacked array.
    best = cv2.blur(bps[0], (k, k))
    label = np.zeros(best.shape, np.int32)
    for ci in range(1, len(bps)):
        v = cv2.blur(bps[ci], (k, k))
        better = v > best
        label[better] = ci
        np.maximum(best, v, out=best)
    label[fg == 0] = -1
    return fg, label


def propose(bgr, hsv, exemplars, cfg):
    """Run the full search. Returns (regions, debug).

    region = dict(cls=index of the class mask it came from, box=(x,y,w,h), area, mask_full)
    """
    s = cfg["search"]
    img_hist = scene_hist(hsv, cfg) if s.get("ratio_backproject") else None
    bps = [backproject(hsv, ex, cfg, img_hist) for ex in exemplars]
    fg, label = foreground_and_labels(bps, cfg)
    regions, debug = [], {"bp": bps, "label": label, "fg": fg, "masks": [], "inst": [], "dist": [], "seeds": []}
    for ci, ex in enumerate(exemplars):
        mask = clean_mask((label == ci).astype(np.uint8) * 255, cfg)
        inst, dbg = split_instances(bgr, mask, ex.radius, cfg)
        debug["masks"].append(mask)
        debug["inst"].append(inst)
        debug["dist"].append(dbg["dist"])
        debug["seeds"].append(dbg["seeds"])
        min_area = s["min_area_frac"] * ex.area
        open_k = _kernel(s["open_ksize"])
        # Work on each region's bounding-box crop: cost scales with the object, not the image.
        # (Full-image ops per region made this stage 10x slower: 120 full-size distance transforms.)
        pending = []
        n_inst, _, stats, _ = cv2.connectedComponentsWithStats((inst > 0).astype(np.uint8))
        for k in range(1, inst.max() + 1):
            m = (inst == k).astype(np.uint8) * 255
            x, y, w, h = cv2.boundingRect(m)
            if w and h:
                pending.append((m[y:y + h, x:x + w], x, y))
        while pending:
            m, ox, oy = pending.pop()
            if cv2.countNonZero(m) < min_area:
                continue
            # Distance map of THIS region alone, so its deepest point is its own centre.
            d = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                      cv2.DIST_L2, 5)[1:-1, 1:-1]
            kept = clip_to_size_prior(m, d, ex.radius * s["max_extent"])
            # Whatever the size prior cut off is a separate object stuck to this one (e.g. the
            # sliver of a fruit hidden behind it). It goes back in the queue as its own candidate.
            rest = cv2.morphologyEx(cv2.subtract(m, kept), cv2.MORPH_OPEN, open_k)
            n, cc, st, _ = cv2.connectedComponentsWithStats(rest)
            for j in range(1, n):
                if st[j, cv2.CC_STAT_AREA] < min_area:
                    continue
                x, y, w, h = st[j, :4]
                pending.append((((cc[y:y + h, x:x + w] == j) * 255).astype(np.uint8), ox + x, oy + y))
            area = int(cv2.countNonZero(kept))
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(kept)
            full = np.zeros(mask.shape, np.uint8)
            full[oy + y:oy + y + h, ox + x:ox + x + w] = kept[y:y + h, x:x + w]
            regions.append({"cls": ci, "box": (int(ox + x), int(oy + y), int(w), int(h)), "area": area, "mask": full})
    return regions, debug


def clip_to_size_prior(region, dist, max_r):
    """Remove the parts of a region farther than max_r from its centre.

    Domain assumption: on a line, every instance of a product is about the same size at a fixed
    camera distance, and the exemplar tells us that size. A region that extends far beyond one
    object's radius has swallowed a piece of a neighbour (e.g. the sliver of an orange hidden behind
    an apple). The centre is the deepest point of the region (distance-transform maximum), which
    sits in the middle of the main object, not in the attached sliver.
    """
    d = np.where(region > 0, dist, 0)
    _, _, _, (cx, cy) = cv2.minMaxLoc(d)
    disc = np.zeros_like(region)
    cv2.circle(disc, (cx, cy), int(max_r), 255, -1)
    return cv2.bitwise_and(region, disc)
