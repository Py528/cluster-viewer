"""Task 1: create 200 fake drone images + COCO annotations.

Drone shape: a plus sign (two arm rectangles) with 4 circles at the arm ends.
The segmentation polygons follow that shape exactly (2 arm polygons + 4 circle
polygons); the image is drawn from the same polygons, so bbox and area match.
"""
import json
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw
from pycocotools.coco import COCO

W, H = 640, 480
N = 200
SKY = (135, 206, 235)          # light blue
GROUND = (150, 111, 51)        # brown
COLORS = {"red": (255, 0, 0), "blue": (0, 0, 255),
          "black": (0, 0, 0), "white": (255, 255, 255)}
CIRCLE_POINTS = 36


def circle_poly(cx, cy, r, n=CIRCLE_POINTS):
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        pts.append([round(cx + r * math.cos(a), 2), round(cy + r * math.sin(a), 2)])
    return pts


def main():
    random.seed(1)
    os.makedirs("data/images", exist_ok=True)

    images, annotations = [], []
    for i in range(1, N + 1):
        color_name = random.choice(["red", "blue", "black", "white"])
        color = COLORS[color_name]
        hw = random.randint(10, 80)            # half-width of the plus
        t = max(4, hw // 4)                    # arm half-thickness
        r = t                                  # circle radius at arm ends
        zone = random.choice(["sky", "ground"])
        margin = hw + r + 5
        if zone == "sky":
            cy = random.randint(margin, 240 - margin)
        else:
            cy = random.randint(240 + margin, 480 - margin)
        cx = random.randint(margin, 640 - margin)

        polys = [
            # horizontal arm
            [[cx - hw, cy - t], [cx + hw, cy - t], [cx + hw, cy + t], [cx - hw, cy + t]],
            # vertical arm
            [[cx - t, cy - hw], [cx + t, cy - hw], [cx + t, cy + hw], [cx - t, cy + hw]],
        ]
        for dx, dy in [(-hw, 0), (hw, 0), (0, -hw), (0, hw)]:
            polys.append(circle_poly(cx + dx, cy + dy, r))

        # image drawn from the same polygons
        img = Image.new("RGB", (W, H), SKY)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 240, W, H], fill=GROUND)
        for p in polys:
            draw.polygon([tuple(pt) for pt in p], fill=color)
        fname = f"{i:04d}.jpg"
        img.save(os.path.join("data/images", fname), quality=95)

        # segmentation polygons; area and bbox are filled in below from
        # COCO's own annToMask so they match exactly what step1 will see
        seg = [[c for pt in p for c in pt] for p in polys]
        images.append({"id": i, "file_name": fname, "width": W, "height": H})
        annotations.append({"id": i, "image_id": i, "category_id": 1,
                            "iscrowd": 0, "area": 0, "bbox": [0, 0, 0, 0],
                            "segmentation": seg})

    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "drone"}]}
    path = "data/annotations.json"
    with open(path, "w") as f:
        json.dump(coco, f)

    api = COCO(path)
    for ann in annotations:
        m = api.annToMask(ann)
        ys, xs = np.nonzero(m)
        ann["area"] = int(len(xs))
        ann["bbox"] = [int(xs.min()), int(ys.min()),
                       int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    with open(path, "w") as f:
        json.dump(coco, f)

    print(f"wrote {len(images)} images to data/images")
    print(f"wrote {len(annotations)} annotations to data/annotations.json")
    print(f"categories: {[c['name'] for c in coco['categories']]}")


if __name__ == "__main__":
    main()