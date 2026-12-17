"""COCO mask lookup: ann_id -> segmentation polygon. Pure (JSON only), no
streamlit, so thumbs/tabs stay lightweight and testable.

The dataset's objects.parquet carries an `ann_id` (COCO annotation id) column;
data/annotations.json holds the segmentation polygons. Masks are axis-aligned
rectangle polygons for this dataset, but the polygon is drawn generically so
non-rectangular masks work too.

Depends on: constants.
"""
from __future__ import annotations

import json

from . import constants as C

_cache: dict[int, list] | None = None


def _load() -> dict[int, list]:
    """ann_id -> segmentation (list of polygons), loaded once per process."""
    global _cache
    if _cache is None:
        _cache = {}
        if C.ANNOTATIONS_JSON.exists():
            try:
                data = json.loads(C.ANNOTATIONS_JSON.read_text())
                for ann in data.get("annotations", []):
                    if ann.get("segmentation"):
                        _cache[int(ann["id"])] = ann["segmentation"]
            except Exception:
                pass  # malformed/missing -> empty map, caller falls back
    return _cache


def polygon_for(row) -> list | None:
    """Flat [x0, y0, x1, y1, ...] polygon for an object's ann_id, else None.

    `row` is a pandas Series (or anything with .get). Returns None when ann_id
    is absent/NaN or the annotation has no segmentation.
    """
    get = getattr(row, "get", None)
    ann_id = get("ann_id") if callable(get) else None
    try:
        ann_id = int(ann_id)
    except (TypeError, ValueError):
        return None
    seg = _load().get(ann_id)
    if not seg:
        return None
    return seg[0]
