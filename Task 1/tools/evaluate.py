"""Score pipeline outputs against ground truth.

Metrics (one row per scenario, so weaknesses are visible, not averaged away):

  count_gt / count_pred / count_acc   1 - |pred-gt|/gt
  cross_P / cross_R                   precision / recall of crossing EVENTS
                                      (P<1 = double counts / ghosts, R<1 = misses).
                                      Pred event matched to a GT event if it is
                                      within 4 s and 25 px across the belt.
  obj_MAE / obj_MAPE                  per-object speed error (cm/s, %) over all frames:
                                      each predicted object is matched to the
                                      nearest GT object in the same frame (<=15 px)
  id_switches                         sum over GT objects of (#pred IDs seen - 1)
  belt_MAE / belt_MAPE                belt speed error over all frames (MAPE only where GT>1)
  stop_lat_s / start_lat_s            mean delay until STOPPED / RUNNING is shown
  fps                                 processing speed (detection+tracking+flow)

Usage:
  python tools/evaluate.py                     # runs pipeline on all data/sim videos, then scores
  python tools/evaluate.py --backend mog2      # score the naive baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.pipeline import run  # noqa: E402


def match_events(gt: pd.DataFrame, pr: pd.DataFrame, fps: float, roi_y: int):
    pairs, used = [], set()
    cand = []
    for i, g in gt.iterrows():
        for j, p in pr.iterrows():
            dt = abs(p.frame - g.frame) / fps
            dy = abs((p.cy) - g.cy)
            if dt <= 4.0 and dy <= 25:
                cand.append((dt, i, j))
    used_g = set()
    for dt, i, j in sorted(cand):
        if i not in used_g and j not in used:
            used_g.add(i); used.add(j); pairs.append((i, j))
    return pairs


def latencies(gt_belt: np.ndarray, pred_state: np.ndarray, fps: float):
    stops, starts = [], []
    moving = gt_belt > 0.5
    for f in range(1, len(gt_belt)):
        if moving[f - 1] and not moving[f]:  # GT stop onset
            k = next((k for k in range(f, len(pred_state)) if pred_state[k] == "STOPPED"), None)
            if k is not None: stops.append((k - f) / fps)
        if not moving[f - 1] and moving[f]:
            k = next((k for k in range(f, len(pred_state)) if pred_state[k] == "RUNNING"), None)
            if k is not None: starts.append((k - f) / fps)
    return (np.mean(stops) if stops else np.nan), (np.mean(starts) if starts else np.nan)


def score(name: str, data_dir: Path, out_dir: Path, summary: dict) -> dict:
    meta = json.loads((data_dir / f"{name}_meta.json").read_text())
    fps = meta["fps"]
    gt_fr = pd.read_csv(data_dir / f"{name}_gt_frames.csv")
    gt_ob = pd.read_csv(data_dir / f"{name}_gt_objects.csv")
    gt_ev = pd.read_csv(data_dir / f"{name}_gt_events.csv")
    pr_fr = pd.read_csv(out_dir / "frames.csv")
    pr_ob = pd.read_csv(out_dir / "objects.csv")
    pr_ev = pd.read_csv(out_dir / "events.csv")

    # --- count + crossing events
    pairs = match_events(gt_ev, pr_ev, fps, meta["roi"][1])
    n_gt, n_pr = len(gt_ev), len(pr_ev)
    P = len(pairs) / n_pr if n_pr else 1.0
    R = len(pairs) / n_gt if n_gt else 1.0

    # --- per-object speed + id switches (frame-wise nearest-centroid matching)
    errs, apes, ids_per_gt = [], [], {}
    gt_by_f = {f: g for f, g in gt_ob.groupby("frame")}
    for f, p in pr_ob.groupby("frame"):
        g = gt_by_f.get(f)
        if g is None:
            continue
        gxy = g[["cx", "cy"]].to_numpy()
        for _, row in p.iterrows():
            d = np.hypot(*(gxy - [row.cx, row.cy]).T)
            k = int(np.argmin(d))
            if d[k] > 15:
                continue
            gid = int(g.iloc[k].obj_id)
            ids_per_gt.setdefault(gid, set()).add(int(row.track_id))
            if not np.isnan(row.speed_cm_s):
                gs = g.iloc[k].speed_cm_s
                errs.append(abs(row.speed_cm_s - gs))
                if gs > 1:
                    apes.append(abs(row.speed_cm_s - gs) / gs)
    id_sw = sum(len(s) - 1 for s in ids_per_gt.values())

    # --- belt speed
    n = min(len(gt_fr), len(pr_fr))
    gb, pb = gt_fr.belt_cm_s.to_numpy()[1:n], pr_fr.belt_cm_s.to_numpy()[1:n]
    belt_mae = float(np.mean(np.abs(pb - gb)))
    mv = gb > 1
    belt_mape = float(np.mean(np.abs(pb[mv] - gb[mv]) / gb[mv])) if mv.any() else np.nan
    stop_lat, start_lat = latencies(gt_fr.belt_cm_s.to_numpy()[:n], pr_fr.belt_state.to_numpy()[:n], fps)

    return {"scenario": name, "count_gt": n_gt, "count_pred": n_pr,
            "count_acc": 1 - abs(n_pr - n_gt) / n_gt if n_gt else np.nan,
            "cross_P": P, "cross_R": R,
            "obj_MAE": float(np.mean(errs)) if errs else np.nan,
            "obj_MAPE": float(np.mean(apes)) * 100 if apes else np.nan,
            "id_switches": id_sw,
            "belt_MAE": belt_mae, "belt_MAPE": belt_mape * 100,
            "stop_lat_s": stop_lat, "start_lat_s": start_lat, "fps": summary["proc_fps"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/sim")
    ap.add_argument("--config", default="configs/sim.yaml")
    ap.add_argument("--backend", choices=["classical", "yolo", "mog2"])
    ap.add_argument("--out", default="outputs/eval")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.backend:
        cfg["detector"]["backend"] = a.backend
    data = Path(a.data)
    rows = []
    for meta_file in sorted(data.glob("*_meta.json")):
        name = meta_file.name.replace("_meta.json", "")
        out = Path(a.out) / cfg["detector"]["backend"] / name
        summary = run(str(data / f"{name}.mp4"), cfg, out)
        rows.append(score(name, data, out, summary))
    df = pd.DataFrame(rows).set_index("scenario")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string())
    md = Path(a.out) / f"metrics_{cfg['detector']['backend']}.md"
    md.write_text(df.round(3).to_markdown())
    print(f"\nsaved {md}")


if __name__ == "__main__":
    main()
