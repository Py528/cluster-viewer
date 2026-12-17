"""Convert the YOLO bbox dataset (drone_random_5pc) to the pipeline's COCO input.

Images are copied to data/images; annotations written to data/annotations.json.
YOLO labels are bboxes only, so segmentation is a rectangle polygon around each
box; bbox and area are integer-exact (annToMask of an axis-aligned integer
rectangle returns exactly w*h pixels).

Usage: python convert_to_coco.py   (run from the project folder)
"""
import glob
import json
import os
import shutil

from PIL import Image

SRC = "drone_random_5pc"
SPLITS = ["train", "val"]


def main():
    os.makedirs("data/images", exist_ok=True)

    images, annotations = [], []
    ann_id = 0
    img_id = 0
    n_boxes = n_skipped = 0

    for split in SPLITS:
        label_dir = os.path.join(SRC, "labels", split)
        for img_path in sorted(glob.glob(os.path.join(SRC, "images", split, "*.jpg"))):
            with Image.open(img_path) as im:
                W, H = im.size
            stem = os.path.splitext(os.path.basename(img_path))[0]
            img_id += 1
            images.append({"id": img_id,
                           "file_name": os.path.basename(img_path),
                           "width": W, "height": H})
            shutil.copy2(img_path, os.path.join("data/images",
                                                os.path.basename(img_path)))

            label_path = os.path.join(label_dir, stem + ".txt")
            if not os.path.exists(label_path):
                continue
            with open(label_path) as f:
                for line in f:
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) < 5:
                        n_skipped += 1
                        continue
                    if len(parts) > 5:
                        print(f"WARNING: {label_path}: {len(parts)} tokens, "
                              "using first 4 numbers as bbox")
                    cls = int(parts[0])
                    cx, cy, bw, bh = (float(x) for x in parts[1:5])
                    x0 = int(round((cx - bw / 2) * W))
                    y0 = int(round((cy - bh / 2) * H))
                    x1 = int(round((cx + bw / 2) * W))
                    y1 = int(round((cy + bh / 2) * H))
                    x0, x1 = max(0, x0), min(W, x1)
                    y0, y1 = max(0, y0), min(H, y1)
                    if x1 <= x0 or y1 <= y0:
                        n_skipped += 1
                        continue
                    ann_id += 1
                    n_boxes += 1
                    annotations.append({
                        "id": ann_id, "image_id": img_id, "category_id": 1,
                        "iscrowd": 0,
                        "area": (x1 - x0) * (y1 - y0),
                        "bbox": [x0, y0, x1 - x0, y1 - y0],
                        "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]],
                    })

    with open("data/annotations.json", "w") as f:
        json.dump({"images": images, "annotations": annotations,
                   "categories": [{"id": 1, "name": "drone"}]}, f)

    print(f"images: {len(images)}")
    print(f"annotations: {len(annotations)}")
    print(f"skipped boxes (malformed/degenerate): {n_skipped}")
    print(f"images copied to data/images")


if __name__ == "__main__":
    main()