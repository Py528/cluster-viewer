"""Task 2: read COCO masks, make context + masked crops, write objects.parquet.

One row per drone object. Skips empty masks (count printed).
Stops if data/corrections.csv exists (ids can change when this re-runs),
unless --remap is passed: then it backs the file up and remaps correction ids
to the new ones via the image_file+bbox identity key.
"""
import csv
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools.coco import COCO


def make_crops(img, mask, pad=0.5):
    """(context, masked) crops for one annotation.

    context: RGB window around the mask bounding box, padded by `pad` of the
    box size (clipped to the image). masked: the tight bbox crop with every
    non-mask pixel painted mid-gray (127,127,127).
    """
    ys, xs = mask.nonzero()
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    h, w = mask.shape
    context = img[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    masked = img.copy()
    masked[mask == 0] = (127, 127, 127)
    masked = masked[y0:y1, x0:x1]
    return context, masked


def size_of(area_px):
    """COCO-style size bucket: small < 32^2 px, medium < 96^2 px, else large."""
    if area_px < 32 * 32:
        return "small"
    if area_px < 96 * 96:
        return "medium"
    return "large"


def _bbox_key(row) -> tuple:
    """Stable identity of an object across step1 re-runs: image + bbox."""
    return (str(row["image_file"]), int(row["bbox_x"]), int(row["bbox_y"]),
            int(row["bbox_w"]), int(row["bbox_h"]))


def remap_correction_rows(rows, old_id_to_key: dict, new_key_to_id: dict):
    """Remap (id, column, value) correction rows from old ids to new ids via
    the image+bbox key. Returns (remapped_rows, dropped_count): a row is
    dropped when its old id is unknown or its key has no new match."""
    out, dropped = [], 0
    for oid, col, val in rows:
        key = old_id_to_key.get(int(oid))
        nid = new_key_to_id.get(key) if key is not None else None
        if nid is None:
            dropped += 1
            continue
        out.append((nid, col, val))
    return out, dropped


def main():
    """Read data/annotations.json + data/images, write data/objects.parquet
    and data/crops/. Refuses to run while data/corrections.csv exists (ids
    would shift and corrections would point at the wrong objects) unless
    --remap is passed: then it backs the file up and remaps ids via the
    image_file+bbox key."""
    corrections_path = "data/corrections.csv"
    remap = "--remap" in sys.argv
    if os.path.exists(corrections_path):
        if not remap:
            print("ERROR: data/corrections.csv exists.")
            print("Object ids can change when step1 re-runs, so corrections would point")
            print("at the wrong objects. Re-run with --remap to back it up and remap ids")
            print("via image_file+bbox, or move/delete it yourself. This script will not")
            print("delete it.")
            sys.exit(1)
        if not os.path.exists("data/objects.parquet"):
            print("ERROR: --remap needs the previous data/objects.parquet to build the")
            print("old->new id mapping; not found. Move/delete corrections.csv and")
            print("re-run.")
            sys.exit(1)

    coco = COCO("data/annotations.json")
    os.makedirs("data/crops", exist_ok=True)

    rows = []
    skipped = 0
    for ann in coco.loadAnns(coco.getAnnIds()):
        info = coco.loadImgs(ann["image_id"])[0]
        name = coco.loadCats(ann["category_id"])[0]["name"]
        mask = coco.annToMask(ann)
        if mask.sum() == 0:
            skipped += 1
            continue
        img = np.array(Image.open(os.path.join("data/images", info["file_name"])).convert("RGB"))
        context, masked = make_crops(img, mask)
        oid = len(rows)
        context_path = f"data/crops/{oid}_context.png"
        masked_path = f"data/crops/{oid}_masked.png"
        Image.fromarray(context).save(context_path)
        Image.fromarray(masked).save(masked_path)
        area_px = int(mask.sum())
        rows.append({
            "id": oid,
            "ann_id": int(ann["id"]),  # COCO annotation id -> mask lookup
            "image_file": info["file_name"],
            "category": name,
            "bbox_x": int(ann["bbox"][0]),
            "bbox_y": int(ann["bbox"][1]),
            "bbox_w": int(ann["bbox"][2]),
            "bbox_h": int(ann["bbox"][3]),
            "area_px": area_px,
            "area_frac": area_px / (info["height"] * info["width"]),
            "size": size_of(area_px),
            "context_path": context_path,
            "masked_path": masked_path,
        })

    df = pd.DataFrame(rows, columns=["id", "ann_id", "image_file", "category",
                                     "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                                     "area_px", "area_frac", "size",
                                     "context_path", "masked_path"])
    if remap and os.path.exists(corrections_path):
        old = pd.read_parquet("data/objects.parquet")
        old_id_to_key = {int(r["id"]): _bbox_key(r) for _, r in old.iterrows()}
        new_key_to_id = {_bbox_key(r): int(r["id"]) for r in rows}
        corr = pd.read_csv(corrections_path,
                           dtype={"id": int, "column": str, "value": str})
        remapped, dropped = remap_correction_rows(
            list(corr[["id", "column", "value"]].itertuples(index=False, name=None)),
            old_id_to_key, new_key_to_id)
        os.replace(corrections_path, corrections_path + ".bak")
        with open(corrections_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "column", "value"])
            w.writerows(remapped)
        print(f"corrections remapped: {len(remapped)} kept, {dropped} dropped "
              f"(backup at {corrections_path}.bak)")
    df.to_parquet("data/objects.parquet", index=False)
    print(f"objects written: {len(df)}")
    print(f"empty masks skipped: {skipped}")
    print(f"crops written: {2 * len(df)} files in data/crops")


if __name__ == "__main__":
    main()