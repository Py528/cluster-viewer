# BUILD REPORT

## Task 1 - requirements.txt, make_fake_data.py
- status: PASS
- command: `../.venv/bin/python make_fake_data.py` then check script (see below)
- output:
  ```
  wrote 200 images to data/images
  wrote 200 annotations to data/annotations.json
  categories: ['drone']
  images=200 annotations=200 area_mismatch=0 bbox_mismatch=0 rect_like=0
  TASK1 CHECK PASSED
  ```
- check: 200 images exist; 200 annotations; for every annotation, area and bbox
  equal the pycocotools annToMask rasterization (0 mismatches) and mask area is
  strictly less than bbox area (0 rectangle-like masks).
- notes: first attempt stored COCO polygons as [x,y] pairs and computed area
  with PIL rasterization; fixed to flat coordinate lists + annToMask-derived
  area/bbox (2 fix attempts).
- environment: uv venv, CPython 3.11.15, 67 packages installed.

## Task 2 - step1_extract.py
- status: pending