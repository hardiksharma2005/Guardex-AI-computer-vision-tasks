"""Config loading + small geometry helpers shared by all modules.

A config may say `base: other.yaml` to inherit everything from another file and
override only what differs (e.g. configs/sim.yaml only sets ROI + calibration).
"""
from __future__ import annotations

from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    return cfg


def axis_index(cfg: dict) -> int:
    """0 if the belt moves along image x, 1 if along y."""
    return 0 if cfg["belt"]["axis"] == "x" else 1
