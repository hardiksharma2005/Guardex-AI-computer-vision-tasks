"""Full pipeline: exemplars -> SEARCH -> DESCRIBE -> DECIDE -> labelled boxes.

    python -m src.pipeline --image data/images/main.jpg --exemplars data/exemplars/main.json
    python -m src.pipeline --image data/images/rows_dark_apples.jpg \
        --exemplars data/exemplars/main.json --exemplar-image data/images/main.jpg

Outputs (outputs/<image-stem>/): annotated.jpg, detections.json (boxes in ORIGINAL image pixels).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .descriptors import describe, describe_exemplar, lbp_image
from .exemplar import build_exemplar, load_exemplar_boxes
from .matcher import decide, nms
from .preprocess import object_scale, prepare
from .proposals import propose
from .viz import draw


class Detector:
    """Build once from exemplars (the 'set-up' an operator does), then run on any number of images."""

    def __init__(self, exemplar_img, exemplar_json, cfg, query_scale=None):
        """query_scale: working scale for query images. Default = the exemplar's scale, i.e. the
        line camera did not move, so objects have the same pixel size in every frame. Pass a value
        when the query comes from a different camera (objects of a different pixel size)."""
        self.cfg = cfg
        orig_boxes = load_exemplar_boxes(exemplar_json, 1.0)
        self.ex_scale = object_scale(orig_boxes.values(), cfg)
        self.query_scale = query_scale or self.ex_scale
        bgr, hsv, scale = prepare(exemplar_img, cfg, self.ex_scale)
        boxes = load_exemplar_boxes(exemplar_json, scale)
        self.names = list(boxes)
        self.exemplars = [build_exemplar(n, hsv, b, cfg) for n, b in boxes.items()]
        lbp = lbp_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        self.ex_descs = [describe_exemplar(hsv, lbp, e, cfg) for e in self.exemplars]

    def __call__(self, img, timings=None):
        cfg = self.cfg
        t = [time.perf_counter()]
        bgr, hsv, scale = prepare(img, cfg, self.query_scale)
        t.append(time.perf_counter())
        regions, _ = propose(bgr, hsv, self.exemplars, cfg)
        t.append(time.perf_counter())
        lbp = lbp_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) if cfg["match"]["w_texture"] > 0 else None
        all_dets = []
        for r in regions:
            x, y, w, h = r["box"]
            # Describe on the region's bounding-box crop only: cost scales with object, not image.
            sl = (slice(y, y + h), slice(x, x + w))
            crop_lbp = lbp[sl] if lbp is not None else np.zeros((h, w), np.uint8)
            desc = describe(hsv[sl], crop_lbp, r["mask"][sl], cfg, self.exemplars[r["cls"]].area)
            all_dets.append(decide(r, desc, self.ex_descs, self.names, cfg))
        accepted = nms([d for d in all_dets if d["accepted"]], cfg["match"]["nms_iou"], cfg["match"].get("contain_thr"))
        t.append(time.perf_counter())
        # back to original-image pixels
        inv = 1.0 / scale
        for d in all_dets:
            d["box"] = tuple(int(round(v * inv)) for v in d["box"])
        if timings is not None:
            timings.update({"prepare_ms": (t[1] - t[0]) * 1e3, "search_ms": (t[2] - t[1]) * 1e3,
                            "decide_ms": (t[3] - t[2]) * 1e3, "total_ms": (t[3] - t[0]) * 1e3})
        rejected = [d for d in all_dets if not d["accepted"]]
        return accepted, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--exemplars", default="data/exemplars/main.json")
    ap.add_argument("--exemplar-image", default=None, help="image the exemplar boxes were drawn on (default: --image)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--show-rejected", action="store_true", help="draw rejected candidates in grey")
    args = ap.parse_args()

    cfg = load_config(args.config)
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    ex_img = img if not args.exemplar_image else cv2.imread(args.exemplar_image)
    det = Detector(ex_img, args.exemplars, cfg)

    timings = {}
    det(img)                                   # warm-up
    accepted, rejected = det(img, timings)

    out = Path(args.out) / Path(args.image).stem
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "annotated.jpg"), draw(img, accepted, det.names, rejected if args.show_rejected else None))
    serial = lambda ds: [{k: v for k, v in d.items()} for d in ds]  # noqa: E731
    (out / "detections.json").write_text(json.dumps(
        {"image": args.image, "exemplars": args.exemplars, "timings": timings,
         "detections": serial(accepted), "rejected": serial(rejected)}, indent=2, default=float))

    counts = {n: sum(d["cls"] == n for d in accepted) for n in det.names}
    print(f"{args.image}: {counts}  ({timings['total_ms']:.1f} ms: prepare {timings['prepare_ms']:.1f}, "
          f"search {timings['search_ms']:.1f}, decide {timings['decide_ms']:.1f})")
    for d in rejected:
        print(f"  rejected {d['box']}: {d['reason']}")
    print(f"  -> {out / 'annotated.jpg'}")


if __name__ == "__main__":
    main()
