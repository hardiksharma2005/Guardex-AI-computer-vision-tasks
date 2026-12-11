"""Two textbook classical baselines, kept to show WHY the main method is built the way it is.

1. Template matching (normalised cross-correlation): slide the exemplar crop over the image at a
   few scales and take every strong peak. It compares raw pixel layouts, so it expects the SAME
   view: rotation, a different highlight position, partial occlusion or a lighting change break it.

2. ORB keypoints + ratio test + RANSAC homography: the standard "find this object" recipe for
   textured, planar things (book covers, logos). Fruit is smooth, round and repetitive: few
   corners, and the corners an apple does have look like the corners of every other apple.

Both return the same detection format as the main pipeline: {"box", "cls", "conf"}.
"""
import cv2
import numpy as np

from .matcher import nms


def template_matching(img, boxes, tmpl_img=None, scales=(0.8, 0.9, 1.0, 1.1, 1.25), thr=0.6, nms_iou=0.3):
    """boxes: {name: (x, y, w, h)} exemplar boxes in img pixels (the same image or another one).

    For each class and scale: TM_CCOEFF_NORMED map, local maxima above thr become detections.
    Class-agnostic NMS then lets the best-scoring template claim each location.
    """
    tmpl_img = img if tmpl_img is None else tmpl_img
    dets = []
    for name, (x, y, w, h) in boxes.items():
        tmpl = tmpl_img[y:y + h, x:x + w]
        for s in scales:
            t = cv2.resize(tmpl, (max(8, int(w * s)), max(8, int(h * s))))
            if t.shape[0] >= img.shape[0] or t.shape[1] >= img.shape[1]:
                continue
            res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
            # local maxima: equal to their dilation over a template-half-sized window
            k = max(3, (min(t.shape[:2]) // 2) | 1)
            peaks = (res >= cv2.dilate(res, np.ones((k, k), np.uint8))) & (res >= thr)
            for py, px in zip(*np.nonzero(peaks)):
                dets.append({"box": (int(px), int(py), t.shape[1], t.shape[0]), "cls": name,
                             "conf": float(res[py, px])})
    return nms(dets, nms_iou)


def orb_homography(img, boxes, tmpl_img=None, max_instances=10, min_inliers=10, ratio=0.75):
    """Find instances one at a time: match template keypoints to image keypoints, fit a homography
    with RANSAC, accept if enough inliers, remove those image keypoints, repeat."""
    tmpl_img = img if tmpl_img is None else tmpl_img
    orb = cv2.ORB_create(nfeatures=3000)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp_i, des_i = orb.detectAndCompute(gray, None)
    dets = []
    if des_i is None:
        return dets
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    for name, (x, y, w, h) in boxes.items():
        tg = cv2.cvtColor(tmpl_img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        kp_t, des_t = orb.detectAndCompute(tg, None)
        if des_t is None or len(kp_t) < 4:
            continue
        alive = np.ones(len(kp_i), bool)
        for _ in range(max_instances):
            idx = np.nonzero(alive)[0]
            if len(idx) < 4:
                break
            knn = bf.knnMatch(des_t, des_i[idx], k=2)
            good = [m for m in (p for p in knn if len(p) == 2) if m[0].distance < ratio * m[1].distance]
            if len(good) < min_inliers:
                break
            src = np.float32([kp_t[m[0].queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_i[idx[m[0].trainIdx]].pt for m in good]).reshape(-1, 1, 2)
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is None or inl.sum() < min_inliers:
                break
            corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
            bx, by, bw, bh = cv2.boundingRect(corners.astype(np.float32))
            dets.append({"box": (int(bx), int(by), int(bw), int(bh)), "cls": name,
                         "conf": float(inl.sum() / len(good))})
            for m, ok in zip(good, inl.ravel()):
                if ok:
                    alive[idx[m[0].trainIdx]] = False
    return dets
