"""Speed benchmark: median and minimum over many interleaved runs, per stage. Run on an otherwise idle machine.

    python tools/benchmark.py --runs 100

Two numbers per image:
  full photo  - includes shrinking the original photo (a 12 MP photo -> ~200 px working image)
  camera-res  - input already at the working resolution, as a line camera configured for the
                job would deliver it; this is the cost of the algorithm itself
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.pipeline import Detector  # noqa: E402

IMAGES = ["main", "exemplar_pair", "rows_dark_apples", "basket_sunlight", "market_stall", "crates_apples_persimmons"]


def bench_pair(det_a, img_a, det_b, img_b, runs, warmup_s=1.0):
    """Time two variants INTERLEAVED (a, b, a, b, ...) after a warm-up, so CPU clock changes
    (laptop power plans ramp the frequency up and down) hit both equally.
    Returns {variant: {stage: (median, min)}}. min = cost of the code itself; median includes
    interference from the rest of the machine."""
    t_end = time.perf_counter() + warmup_s
    while time.perf_counter() < t_end:
        det_a(img_a)
        det_b(img_b)
    rec_a, rec_b = [], []
    for _ in range(runs):
        t = {}
        det_a(img_a, t)
        rec_a.append(t)
        t = {}
        det_b(img_b, t)
        rec_b.append(t)
    out = []
    for rec in (rec_a, rec_b):
        df = pd.DataFrame(rec)
        out.append({k: (df[k].median(), df[k].min()) for k in ["prepare_ms", "search_ms", "decide_ms", "total_ms"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cv2.setNumThreads(cv2.getNumThreads())
    rows = []
    for stem in IMAGES:
        img = cv2.imread(f"data/images/{stem}.jpg")
        det = Detector(img, f"data/exemplars/{stem}.json", cfg)
        s = det.query_scale
        small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        det_small = Detector(small, _scaled_json(stem, s), cfg, query_scale=1.0)
        full, cam = bench_pair(det, img, det_small, small, args.runs)
        rows.append({"image": stem, "photo px": f"{img.shape[1]}x{img.shape[0]}",
                     "working px": f"{small.shape[1]}x{small.shape[0]}",
                     "full photo ms (median / min)": f"{full['total_ms'][0]:.1f} / {full['total_ms'][1]:.1f}",
                     "camera-res ms (median / min)": f"{cam['total_ms'][0]:.1f} / {cam['total_ms'][1]:.1f}",
                     "camera-res FPS (median)": f"{1000 / cam['total_ms'][0]:.0f}",
                     "search / decide ms (median)": f"{cam['search_ms'][0]:.1f} / {cam['decide_ms'][0]:.1f}"})
    df = pd.DataFrame(rows)
    note = (f"CPU: {platform.processor() or platform.machine()}, OpenCV {cv2.__version__}, "
            f"{cv2.getNumThreads()} threads, {args.runs} runs each. Single-image timings, no batching.")
    md = f"### Speed\n\n{note}\n\n" + df.to_markdown(index=False) + "\n"
    out = Path("outputs/eval/F_speed.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)


def _scaled_json(stem, s):
    """Exemplar file rescaled to the working resolution (written to outputs/, not data/)."""
    import json
    d = json.loads(Path(f"data/exemplars/{stem}.json").read_text(encoding="utf-8-sig"))
    d["exemplars"] = {k: [int(round(v * min(1, s))) for v in b] for k, b in d["exemplars"].items()}
    p = Path("outputs/debug") / f"exemplars_{stem}_working.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return str(p)


if __name__ == "__main__":
    main()
