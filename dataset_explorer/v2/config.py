"""Runtime configuration for the v2 UI.

Reads ``super_config.json`` from the app root (dataset_explorer/), deep-merges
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
            "circle_color": "#222222",
            "centroid_color": "#d62728",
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
            "radius_default": 1.0,
            "radius_max": 5.0,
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
    """Recursively overlay `override` onto `base`; non-dict overrides are
    ignored, "_"-prefixed keys are skipped."""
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
        """Recursively wrap nested dicts as _NS; "_"-prefixed keys skipped."""
        for k, v in data.items():
            if k.startswith("_"):
                continue
            setattr(self, k, _NS(v) if isinstance(v, dict) else v)

    def get(self, name, default=None):
        """Attribute access with a default instead of AttributeError."""
        return getattr(self, name, default)

    def __repr__(self):
        """Readable dump of the wrapped values."""
        return f"_NS({ {k: v for k, v in self.__dict__.items()} !r})"


_cache: dict = {"mtime": None, "ns": None}


def _merged() -> dict:
    """Defaults deep-merged with super_config.json, cached by file mtime so
    edits take effect on the next run without a restart."""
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