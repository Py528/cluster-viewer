"""Thumbnail rendering for galleries. Depends on: constants + PIL."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from . import constants as C
from . import masks


def _placeholder_thumb(label: str, w: int = 160, h: int = 120) -> Image.Image:
    """Gray placeholder image with `label` when a crop file is missing."""
    img = Image.new("RGB", (w, h), (235, 237, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([0, h - 18, w, h], fill=(200, 204, 210))
    d.text((6, 4), label, fill=(60, 60, 60))
    return img


def get_thumb(row: pd.Series, mode: str) -> Image.Image:
    """mode: 'context' | 'masked' | 'full' | 'full_mask'. Placeholder if missing."""
    if mode == "full":
        path = C.IMAGES_DIR / str(row.get("image_file", ""))
        if path.exists():
            img = Image.open(path).convert("RGB")
            x, y = int(row["bbox_x"]), int(row["bbox_y"])
            w, h = int(row["bbox_w"]), int(row["bbox_h"])
            d = ImageDraw.Draw(img)
            d.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=3)
            return img.copy()
        img = Image.new("RGB", (320, 240), (225, 228, 233))
        d = ImageDraw.Draw(img)
        d.rectangle([40, 50, 40 + int(row["bbox_w"]), 50 + int(row["bbox_h"])],
                    outline=(230, 30, 30), width=3)
        d.text((6, 6), "image not found", fill=(90, 90, 90))
        return img
    if mode == "full_mask":
        # Full image with the object's COCO mask outline (falls back to the bbox
        # when no segmentation is found for the ann_id).
        path = C.IMAGES_DIR / str(row.get("image_file", ""))
        if path.exists():
            img = Image.open(path).convert("RGB")
            d = ImageDraw.Draw(img)
            poly = masks.polygon_for(row)
            if poly:
                pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)]
                d.line(pts + [pts[0]], fill=(255, 40, 40), width=3)
            else:
                x, y = int(row["bbox_x"]), int(row["bbox_y"])
                w, h = int(row["bbox_w"]), int(row["bbox_h"])
                d.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=3)
            return img.copy()
        img = Image.new("RGB", (320, 240), (225, 228, 233))
        d = ImageDraw.Draw(img)
        d.text((6, 6), "image not found", fill=(90, 90, 90))
        return img
    path = Path(str(row.get("context_path") if mode == "context" else row.get("masked_path") or ""))
    if path.exists():
        return Image.open(path).convert("RGB")
    label = "context crop (missing)" if mode == "context" else "masked crop (missing)"
    return _placeholder_thumb(label)