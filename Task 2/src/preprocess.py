"""Image preparation: one fixed working scale, light denoising, optional white balance, HSV."""
import cv2
import numpy as np


def resize_max_side(img, max_side):
    """Downscale so the long side <= max_side. Returns (image, scale) where scale = new/old.

    Why: cost of every later step is proportional to pixel count, and a 4000 px phone photo
    has ~30x the pixels we need to find a fruit. We never upscale: that adds no information.
    """
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def gray_world(img):
    """Gray-world white balance: scale each channel so the image mean is neutral grey.

    Only valid when the scene is colour-diverse. A basket full of oranges would be pushed
    towards blue, which is why this is off by default and tested as an ablation.
    """
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def object_scale(boxes, cfg):
    """Scale that brings the exemplar objects to the canonical radius (preprocess.target_radius).

    Why normalise to the OBJECT and not the image: every spatial parameter (blur, morphology, vote
    window, seed spacing) is then tuned once for a 32 px object and works for any camera
    resolution, and the cost no longer grows with megapixels. Never upscale.
    """
    radii = [min(w, h) / 2.0 for (_, _, w, h) in boxes]
    return min(1.0, cfg["preprocess"]["target_radius"] / float(np.median(radii)))


def prepare(img, cfg, scale=None):
    """BGR image -> (bgr_work, hsv_work, scale). scale=None: fall back to the max_side rule."""
    p = cfg["preprocess"]
    if scale is None:
        img, scale = resize_max_side(img, p["max_side"])
    elif scale < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    if p.get("white_balance") == "grayworld":
        img = gray_world(img)
    k = p["blur_ksize"]
    if k and k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return img, hsv, scale
