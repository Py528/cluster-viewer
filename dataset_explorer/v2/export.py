"""COCO export: the given objects as COCO JSON with their ORIGINAL masks
(segmentation/bbox/area looked up from annotations.json via ann_id) plus the
current (corrected) attribute values as custom fields.

Pure (JSON only, no streamlit) so it is unit-testable. The caller decides which
rows to export (e.g. shown + non-excluded).

Depends on: constants.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import constants as C

_cache: dict | None = None


def _annotations() -> dict:
    """file_name -> (w, h) and ann_id -> original annotation, loaded once."""
    global _cache
    if _cache is None:
        _cache = {"images": {}, "anns": {}}
        if C.ANNOTATIONS_JSON.exists():
            try:
                data = json.loads(C.ANNOTATIONS_JSON.read_text())
                for im in data.get("images", []):
                    _cache["images"][im["file_name"]] = (im["width"], im["height"])
                for a in data.get("annotations", []):
                    _cache["anns"][int(a["id"])] = a
            except Exception:
                pass  # malformed/missing -> empty; caller falls back to bbox
    return _cache


def _ann_id_of(row) -> int | None:
    """The row's COCO annotation id as int, or None when absent/NaN/unparsable."""
    v = row.get("ann_id") if hasattr(row, "get") else None
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def _bbox_from_row(row) -> list:
    """[x, y, w, h] rectangle from the row's bbox_* columns (export fallback
    when the original mask is unavailable)."""
    x, y = int(row["bbox_x"]), int(row["bbox_y"])
    w, h = int(row["bbox_w"]), int(row["bbox_h"])
    return [x, y, w, h]


def build_coco(df: pd.DataFrame, category_name: str | None = None) -> dict:
    """COCO dict for the rows of `df`. Original masks win; bbox is the fallback
    when no segmentation is found for the ann_id. category_name defaults to the
    mode of the table's `category` column ("object" when absent)."""
    if category_name is None:
        category_name = (str(df["category"].mode()[0])
                         if "category" in df.columns and len(df) else "object")
    anc = _annotations()
    images: list = []
    annotations: list = []
    img_id_by_file: dict = {}
    # corrected/current attributes to carry (only the columns the table has)
    attr_cols = [c for c in ("category", "drone_type", "color", "position", "size")
                 if c in df.columns]

    for _, row in df.iterrows():
        fname = str(row["image_file"])
        if fname not in img_id_by_file:
            w, h = anc["images"].get(fname, (640, 640))
            img_id_by_file[fname] = len(images) + 1
            images.append({"id": img_id_by_file[fname], "file_name": fname,
                           "width": w, "height": h})
        image_id = img_id_by_file[fname]

        orig = anc["anns"].get(_ann_id_of(row))
        if orig is not None:
            segmentation = orig.get("segmentation")
            bbox = orig.get("bbox")
            area = orig.get("area")
        else:  # no ann_id / no segmentation -> rectangle from the bbox
            bbox = _bbox_from_row(row)
            x, y, w, h = bbox
            segmentation = [[x, y, x + w, y, x + w, y + h, x, y + h]]
            area = int(row.get("area_px", w * h))

        annotations.append({
            "id": len(annotations) + 1,          # unique within the export
            "image_id": image_id,
            "category_id": 1,
            "iscrowd": 0,
            "area": area,
            "bbox": bbox,
            "segmentation": segmentation,
            "ann_id": _ann_id_of(row),           # traceability to the source
            # corrected/current attributes (df already has corrections applied):
            **{c: row.get(c) for c in attr_cols},
        })

    return {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": category_name}]}
