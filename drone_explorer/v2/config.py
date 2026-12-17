"""Runtime configuration for the v2 UI.

Reads ``super_config.json`` from the app root (drone_explorer/), deep-merges
it over the hardcoded defaults below, and exposes attribute access.

Robustness contract (the app MUST always run):
  * missing file        -> defaults
  * missing/extra keys  -> defaults / ignored
  * malformed JSON      -> defaults
  * keys starting with "_" (e.g. "_help") are ignored
So editing super_config.json can never crash the app; worst case a bad value
falls back to its default.

Liveness: the merged config is cached by the file's mtime, so an edit to
super_config.json takes effect on the next script run (next interaction) —
no server restart needed.

Dependency: constants only (for defaults). Nothing imports this except the
components that read a knob, so the dependency stays one-directional.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import constants as C

CONFIG_PATH = Path(__file__).resolve().parent.parent / "super_config.json"


def _defaults() -> dict:
    """Every runtime knob with its current (pre-config) value."""
    return {
        "map": {
            "sample_limit": C.MAP_SAMPLE_LIMIT,
            "zoom_factor": C.ZOOM_FACTOR,
            "extent_pad_frac": C.EXTENT_PAD_FRAC,
            "marker_size": 5,
            "height": 520,
            "ring_color": "rgba(120, 120, 120, 0.4)",
            "anchor_ring_color": "rgba(120, 120, 120, 0.55)",
            "centroid_color": "rgba(120, 120, 120, 0.65)",
            "anchor_centroid_color": "rgba(120, 120, 120, 0.8)",
        },
        "filters": {
            "brightness_min": 0.0,
            "brightness_max": 255.0,
            "area_step": 0.001,
            "area_min": 0.0,
            "area_max": 1.0,
            "area_format": "%.5f",
        },
        "radius": {
            "threshold_default": 0.7,
            "all_rings_default": True,
        },
        "gallery": {
            "per_page": C.GALLERY_PER_PAGE,
            "cols": C.GALLERY_COLS,
        },
        "charts": {
            "bridge_limit": C.BRIDGE_LIMIT,
        },
        "analysis": {
            "knn_k": C.KNN_K,
        },
        "appearance": {
            "palette": list(C.PALETTE),
            "color_by": list(C.COLOR_MAP_BY),
        },
    }


def _deep_merge(base: dict, override) -> dict:
    out = dict(base)
    if not isinstance(override, dict):
        return out
    for k, v in override.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class _NS:
    """Read-only attribute namespace built from a nested dict."""

    def __init__(self, data: dict):
        for k, v in data.items():
            if k.startswith("_"):
                continue
            setattr(self, k, _NS(v) if isinstance(v, dict) else v)

    def get(self, name, default=None):
        return getattr(self, name, default)

    def __repr__(self):
        return f"_NS({ {k: v for k, v in self.__dict__.items()} !r})"


_cache: dict = {"mtime": None, "ns": None}


def _merged() -> dict:
    mtime = CONFIG_PATH.stat().st_mtime if CONFIG_PATH.exists() else None
    if _cache["ns"] is not None and _cache["mtime"] == mtime:
        return _cache["ns"]
    data = _defaults()
    if CONFIG_PATH.exists():
        try:
            data = _deep_merge(data, json.loads(CONFIG_PATH.read_text()))
        except Exception:
            pass  # malformed file -> keep defaults
    _cache["mtime"] = mtime
    _cache["ns"] = data
    return data


def cfg() -> _NS:
    """The live config as an attribute-access namespace."""
    return _NS(_merged())