"""Evaluate the pipeline on the real-footage clips against data/real/ground_truth.json.

Runs the pipeline on each clip (unless --no-run), then scores the counted crossings:
  * count accuracy        = 1 - |pred - gt| / gt
  * crossing P / R        = each counted event is matched to at most one ground-truth object
      crackers     : per row (a row crosses in a known frame window, 14 crackers each)
      cookies_mesh : per holder (lattice position -> crossing frame + y; match within
                     6 frames and 40 px, nearest first)
  * belt check (mesh)     = belt speed from surface flow vs the median of the objects' own
                            speeds: two independent measurements of the same thing.
Writes outputs/eval/real_footage.md.

Usage: python tools/eval_real.py [--no-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(name, spec):
    out = ROOT / "outputs" / "real" / name
    subprocess.run([sys.executable, "-m", "src.pipeline", "--video", spec["video"], "--config", spec["config"],
                    "--out", str(out)], cwd=ROOT, check=True)
    return out


def score_rows(events, spec):
    r = spec["rows"]
    pred = pd.cut(events.frame, r["frame_bins"], labels=False).value_counts().reindex(range(len(r["per_row"])), fill_value=0)
    gt = np.array(r["per_row"])
    p = pred.sort_index().to_numpy()
    tp = int(np.minimum(p, gt).sum())
    return tp, int(np.maximum(p - gt, 0).sum()), int(np.maximum(gt - p, 0).sum())


def score_lattice(events, spec):
    lt = spec["lattice"]
    P, L = lt["period_px"], lt["panorama_len_px"]
    gt = np.array([((x + j * P) / lt["panorama_px_per_frame"], y)
                   for x, y in lt["phases_xy"] for j in range(-1, L // P + 2) if 0 <= x + j * P < L])
    used, tp = set(), 0
    for _, e in events.iterrows():
        d = np.abs(gt[:, 0] - e.frame) + np.abs(gt[:, 1] - e.cy) / 10
        for j in np.argsort(d):
            if j not in used and abs(gt[j, 0] - e.frame) < 6 and abs(gt[j, 1] - e.cy) < 40:
                used.add(j)
                tp += 1
                break
    return tp, len(events) - tp, len(gt) - tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true", help="score existing outputs only")
    a = ap.parse_args()
    gt = json.loads((ROOT / "data" / "real" / "ground_truth.json").read_text(encoding="utf-8-sig"))
    rows = []
    for name in ("crackers", "cookies_mesh"):
        spec = gt[name]
        out = ROOT / "outputs" / "real" / name if a.no_run else run(name, spec)
        ev = pd.read_csv(out / "events.csv")
        fr = pd.read_csv(out / "frames.csv")
        ob = pd.read_csv(out / "objects.csv")
        tp, fp, fn = (score_rows if "rows" in spec else score_lattice)(ev, spec)
        belt = fr.loc[fr.belt_state == "RUNNING", "belt_cm_s"].median()
        obj = ob.speed_cm_s.dropna().median()
        rows.append({
            "clip": name, "GT count": spec["count"], "pred": len(ev),
            "count acc": f"{1 - abs(len(ev) - spec['count']) / spec['count']:.3f}",
            "crossing P": f"{tp / max(1, tp + fp):.3f}", "crossing R": f"{tp / max(1, tp + fn):.3f}",
            "FP": fp, "FN": fn,
            "belt cm/s (source)": f"{belt:.1f} ({fr.belt_source.mode()[0]})",
            "median object cm/s": f"{obj:.1f}",
            "ms/frame": f"{fr.proc_ms.median():.1f}",
        })
    df = pd.DataFrame(rows)
    md = df.to_markdown(index=False)
    (ROOT / "outputs" / "eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "eval" / "real_footage.md").write_text(
        "# Real footage vs slit-scan ground truth\n\nSpeeds use an ASSUMED scale (no known-size object in "
        "the clips): compare them with each other, not as absolute truth.\n\n" + md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
