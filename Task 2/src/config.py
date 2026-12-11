"""Load a YAML config. A file may say `inherit: other.yaml` to start from another and override keys."""
from pathlib import Path

import yaml


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path="configs/default.yaml"):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    return cfg
