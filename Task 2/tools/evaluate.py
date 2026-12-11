"""Evaluate everything and write the tables to outputs/eval/*.md.

    python tools/evaluate.py            # all sections
    python tools/evaluate.py --quick    # fewer timing repeats

Sections:
  A. main results      - our method, each image with its OWN exemplars (the intended use)
  B. baselines         - template matching and ORB+RANSAC vs ours, same exemplars, same scale
  C. cross-image       - colour model from main.jpg applied to other photos (size re-given per camera)
  D. robustness        - main.jpg under lighting/colour/blur/noise/JPEG/geometry changes
  E. ablations         - remove one design decision at a time
Annotated images go to outputs/<image>/, outputs/baselines/, outputs/cross/, outputs/robustness/.
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import orb_homography, template_matching  # noqa: E402
from src.config import load_config  # noqa: E402
from src.evaluation import add, load_gt, match, summarize  # noqa: E402
from src.exemplar import load_exemplar_boxes  # noqa: E402
from src.pipeline import Detector  # noqa: E402
from src.preprocess import object_scale  # noqa: E402
from src.viz import draw  # noqa: E402

CLASSES = ["apple", "orange"]
GT_IMAGES = ["main", "rows_dark_apples", "basket_sunlight", "exemplar_pair"]
NO_GT_IMAGES = ["market_stall", "crates_apples_persimmons"]
OUT = Path("outputs")


def img_path(stem):
    return f"data/images/{stem}.jpg"


def ex_path(stem):
    return f"data/exemplars/{stem}.json"


def median_ms(fn, repeats):
    fn()  # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def run_ours(img, ex_img, ex_json, cfg, query_scale=None, repeats=0):
    det = Detector(ex_img, ex_json, cfg, query_scale)
    acc, rej = det(img)
    ms = median_ms(lambda: det(img), repeats) if repeats else float("nan")
    return acc, rej, ms


def run_baseline(kind, img, ex_img, ex_json, cfg, query_scale=None, repeats=0):
    """Baselines run at the SAME object-normalised scale as our method, so timing and template
    size are a fair comparison."""
    boxes = load_exemplar_boxes(ex_json, 1.0)
    s_ex = object_scale(boxes.values(), cfg)
    s_q = query_scale or s_ex
    rs = lambda im, s: cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else im  # noqa: E731
    q, e = rs(img, s_q), rs(ex_img, s_ex)
    sb = {k: tuple(int(round(v * min(1, s_ex))) for v in b) for k, b in boxes.items()}
    fn = (lambda: template_matching(q, sb, tmpl_img=e)) if kind == "template" else (lambda: orb_homography(q, sb, tmpl_img=e))
    dets = fn()
    ms = median_ms(fn, repeats) if repeats else float("nan")
    inv = 1.0 / min(1, s_q)
    for d in dets:
        d["box"] = tuple(int(round(v * inv)) for v in d["box"])
    return dets, ms


def row(name, summ, ms=None, extra=None):
    a = summ["all"]
    r = {"case": name, "GT": a["gt"], "pred": a["pred"], "TP": a["tp"], "FP": a["fp"], "FN": a["fn"],
         "confused": a["confused"], "P": a["P"], "R": a["R"], "F1": a["F1"], "mIoU": a["mIoU"]}
    if ms is not None:
        r["ms"] = ms
    if extra:
        r.update(extra)
    return r


def write(df, name, title, note=""):
    p = OUT / "eval" / f"{name}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    df = df.apply(lambda col: col.map(lambda v: f"{v:.2f}" if isinstance(v, float) and v == v else ("-" if isinstance(v, float) else v)))
    md = f"### {title}\n\n{note}\n\n" + df.to_markdown(index=False, floatfmt=".2f") + "\n"
    p.write_text(md, encoding="utf-8")
    print("\n" + md)


# ----------------------------------------------------------------------------- A
def section_main(cfg, repeats):
    rows, total = [], {}
    for stem in GT_IMAGES + NO_GT_IMAGES:
        img = cv2.imread(img_path(stem))
        acc, rej, ms = run_ours(img, img, ex_path(stem), cfg, repeats=repeats)
        d = OUT / stem
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "annotated.jpg"), draw(img, acc, CLASSES))
        gt = load_gt(img_path(stem))
        counts = {c: sum(x["cls"] == c for x in acc) for c in CLASSES}
        if gt is None:
            rows.append({"image": stem, "class": "(no GT)", "GT": "-", "pred": f"{counts['apple']} a / {counts['orange']} o",
                         "TP": "-", "FP": "-", "FN": "-", "confused": "-", "P": "-", "R": "-", "F1": "-", "mIoU": "-", "ms": ms})
            continue
        m = match(acc, gt, CLASSES)
        total = add(total, m)
        s = summarize(m)
        for c in CLASSES + ["all"]:
            x = s[c]
            rows.append({"image": stem, "class": c, "GT": x["gt"], "pred": x["pred"], "TP": x["tp"], "FP": x["fp"],
                         "FN": x["fn"], "confused": x["confused"], "P": x["P"], "R": x["R"], "F1": x["F1"],
                         "mIoU": x["mIoU"], "ms": ms if c == "all" else ""})
    s = summarize(total)
    for c in CLASSES + ["all"]:
        x = s[c]
        rows.append({"image": "TOTAL (4 GT images)", "class": c, "GT": x["gt"], "pred": x["pred"], "TP": x["tp"],
                     "FP": x["fp"], "FN": x["fn"], "confused": x["confused"], "P": x["P"], "R": x["R"],
                     "F1": x["F1"], "mIoU": x["mIoU"], "ms": ""})
    write(pd.DataFrame(rows), "A_main_results", "A. Main results: one exemplar per class, drawn on the same image",
          "IoU >= 0.5, PASCAL VOC matching, 'difficult' slivers ignored. ms here is indicative only: use F_speed.md "
          "(tools/benchmark.py, interleaved and warmed up) for timing. market_stall and crates have no GT (40-70 objects): judged visually.")


# ----------------------------------------------------------------------------- B
def section_baselines(cfg, repeats):
    rows = []
    for method in ["template", "orb", "ours"]:
        total, times = {}, []
        for stem in GT_IMAGES:
            img = cv2.imread(img_path(stem))
            if method == "ours":
                dets, _, ms = run_ours(img, img, ex_path(stem), cfg, repeats=repeats)
            else:
                dets, ms = run_baseline(method, img, img, ex_path(stem), cfg, repeats=repeats)
                d = OUT / "baselines"
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{method}_{stem}.jpg"), draw(img, dets, CLASSES))
            m = match(dets, load_gt(img_path(stem)), CLASSES)
            total = add(total, m)
            times.append(ms)
            rows.append(row(f"{method} / {stem}", summarize(m), ms))
        rows.append(row(f"**{method} / TOTAL**", summarize(total), float(np.mean(times))))
    write(pd.DataFrame(rows), "B_baselines", "B. Baselines vs ours (same exemplars, same working scale)",
          "template = multi-scale normalised cross-correlation; orb = ORB keypoints + ratio test + RANSAC homography.")


# ----------------------------------------------------------------------------- C
def section_cross(cfg):
    """Colour from main.jpg's exemplars; the only thing taken from the query photo is the object SIZE
    (its own exemplar box size -> working scale), i.e. a one-number camera calibration."""
    rows = []
    main = cv2.imread(img_path("main"))
    for stem in GT_IMAGES[1:]:
        img = cv2.imread(img_path(stem))
        own = load_exemplar_boxes(ex_path(stem), 1.0)
        q_scale = object_scale(own.values(), cfg)
        acc, _, _ = run_ours(img, main, ex_path("main"), cfg, query_scale=q_scale)
        d = OUT / "cross"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{stem}.jpg"), draw(img, acc, CLASSES))
        m = match(acc, load_gt(img_path(stem)), CLASSES)
        own_acc, _, _ = run_ours(img, img, ex_path(stem), cfg)
        own_f1 = summarize(match(own_acc, load_gt(img_path(stem)), CLASSES))["all"]["F1"]
        rows.append(row(stem, summarize(m), extra={"F1 with own exemplars": own_f1}))
    write(pd.DataFrame(rows), "C_cross_image", "C. Cross-image: exemplars from main.jpg, applied to other photos",
          "Colour model from main.jpg; only the object size is taken from the query photo (one-number calibration "
          "for a different camera distance).")


# ----------------------------------------------------------------------------- D
def _rot90_box(b, H):
    x, y, w, h = b
    return [H - (y + h), x, h, w]


def perturbations(img, gt):
    H, W = img.shape[:2]
    f = img.astype(np.float32)
    rng = np.random.default_rng(0)
    yield "clean", img, gt, 1.0
    yield "darker x0.6", np.clip(f * 0.6, 0, 255).astype(np.uint8), gt, 1.0
    yield "brighter x1.4", np.clip(f * 1.4, 0, 255).astype(np.uint8), gt, 1.0
    yield "warm cast (R+15%, B-15%)", np.clip(f * [0.85, 1.0, 1.15], 0, 255).astype(np.uint8), gt, 1.0
    yield "cool cast (B+15%, R-15%)", np.clip(f * [1.15, 1.0, 0.85], 0, 255).astype(np.uint8), gt, 1.0
    yield "gaussian blur sigma 3", cv2.GaussianBlur(img, (0, 0), 3), gt, 1.0
    yield "gaussian noise sigma 15", np.clip(f + rng.normal(0, 15, f.shape), 0, 255).astype(np.uint8), gt, 1.0
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 15])
    yield "JPEG quality 15", cv2.imdecode(enc, cv2.IMREAD_COLOR), gt, 1.0
    yield "rotated 90 deg", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), \
        [{**g, "box": _rot90_box(g["box"], H)} for g in gt], 1.0
    yield "mirrored", cv2.flip(img, 1), [{**g, "box": [W - g["box"][0] - g["box"][2], *g["box"][1:]]} for g in gt], 1.0
    for s in (0.5, 1.5):
        im = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        g2 = [{**g, "box": [round(v * s) for v in g["box"]]} for g in gt]
        yield f"zoom x{s} (camera moved, size NOT re-given)", im, g2, None
        yield f"zoom x{s} (size re-given)", im, g2, s


def section_robustness(cfg):
    """Exemplars are drawn ONCE on the clean image (operator set-up); then the scene changes."""
    clean = cv2.imread(img_path("main"))
    gt = load_gt(img_path("main"))
    ex_scale = object_scale(load_exemplar_boxes(ex_path("main"), 1.0).values(), cfg)
    rows = []
    d = OUT / "robustness"
    d.mkdir(parents=True, exist_ok=True)
    for name, im, g, s in perturbations(clean, gt):
        q = ex_scale / s if s else None   # s=None: keep the set-up scale, i.e. the size prior is now wrong
        if s is None and "zoom" in name:
            q = ex_scale
        acc, _, _ = run_ours(im, clean, ex_path("main"), cfg, query_scale=q)
        cv2.imwrite(str(d / f"{name.split(' (')[0].replace(' ', '_')}{'_noresize' if s is None else ''}.jpg"),
                    draw(im, acc, CLASSES))
        rows.append(row(name, summarize(match(acc, g, CLASSES))))
    write(pd.DataFrame(rows), "D_robustness", "D. Robustness on main.jpg (exemplars drawn once on the clean image)")


# ----------------------------------------------------------------------------- E
ABLATIONS = [
    ("full method (default)", {}),
    ("+ LBP texture (w=0.5)", {"match": {"w_texture": 0.5}}),
    ("no histogram smoothing", {"exemplar": {"hist_sigma": 0}}),
    ("no neighbourhood class vote", {"search": {"vote_ksize": 1}}),
    ("no watershed split", {"search": {"peak_frac": 1000}}),
    ("no size prior", {"search": {"max_extent": 1000}}),
    ("no ratio test", {"match": {"ratio": 1.0}}),
    ("no containment suppression", {"match": {"contain_thr": None}}),
    ("+ Swain-Ballard ratio back-projection", {"search": {"ratio_backproject": True}}),
    ("gray-world white balance on", {"preprocess": {"white_balance": "grayworld"}}),
    ("native resolution (no object scaling)", {"preprocess": {"target_radius": 100000}}),
]


def _deep_update(d, u):
    for k, v in u.items():
        d[k] = _deep_update(d.get(k, {}), v) if isinstance(v, dict) else v
    return d


def section_ablation(cfg, repeats):
    rows = []
    for name, change in ABLATIONS:
        c = _deep_update(copy.deepcopy(cfg), change)
        total, times, per_img = {}, [], {}
        for stem in GT_IMAGES:
            img = cv2.imread(img_path(stem))
            acc, _, ms = run_ours(img, img, ex_path(stem), c, repeats=repeats)
            m = match(acc, load_gt(img_path(stem)), CLASSES)
            total = add(total, m)
            per_img[f"F1 {stem[:6]}"] = summarize(m)["all"]["F1"]
            times.append(ms)
        rows.append(row(name, summarize(total), float(np.mean(times)), per_img))
    write(pd.DataFrame(rows), "E_ablation", "E. Ablations: remove one decision at a time (4 GT images, totals)",
          "ms = mean over the 4 images of the median run time.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=["A", "B", "C", "D", "E"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    reps = 5 if args.quick else 30
    if "A" in args.only:
        section_main(cfg, reps)
    if "B" in args.only:
        section_baselines(cfg, max(3, reps // 3))
    if "C" in args.only:
        section_cross(cfg)
    if "D" in args.only:
        section_robustness(cfg)
    if "E" in args.only:
        section_ablation(cfg, max(3, reps // 3))


if __name__ == "__main__":
    main()
