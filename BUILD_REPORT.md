# BUILD REPORT

## Task 1 - requirements.txt, make_fake_data.py
- status: PASS
- command: `../.venv/bin/python make_fake_data.py` then check script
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
- status: PASS
- command: `../.venv/bin/python step1_extract.py` then check script
- output:
  ```
  objects written: 200
  empty masks skipped: 0
  crops written: 400 files in data/crops
  rows=200 ids ok crops_opened=400
  TASK2 CHECK PASSED
  ```
- stop-guard test (override 3): created dummy data/corrections.csv, ran step1 ->
  ```
  ERROR: data/corrections.csv exists. ...
  exit=1
  ```
  file was NOT deleted by the script (dummy then removed manually; it was
  test scaffolding I created, not user data).
- crops saved as PNG to keep colors exact for the step2 color check.

## Task 3 - step2_attributes.py (color, brightness, sharpness)
- status: PASS
- command: `../.venv/bin/python step2_attributes.py` then check script
- output:
  ```
  rows updated: 200
  color counts: {'red': 60, 'white': 49, 'black': 49, 'blue': 42}
  color matches: 200/200
  TASK3 CHECK PASSED
  ```
- check: regenerated ground-truth colors with the same seed/call order as
  make_fake_data; 200/200 match. brightness in [0,255], sharpness >= 0.

## Task 4 - step2_attributes.py add position and type
- status: PASS
- command: `../.venv/bin/python step2_attributes.py` then check script
- output:
  ```
  device: mps
  rows updated: 200
  color counts: {'red': 60, 'white': 49, 'black': 49, 'blue': 42}
  position counts: {'flying': 165, 'unsure': 35}
  drone_type counts: {'unsure': 171, 'quadcopter': 28, 'fixed-wing': 1}
  position_conf range: 0.504 0.976
  type_conf range: 0.332 0.792
  TASK4 CHECK PASSED
  ```
- check: position in {ground,flying,unsure}, drone_type in the 5 allowed values,
  confs in [0,1], no nulls. Guesses are noisy on fake plus-shape drones, as
  expected; the Edit tab exists for corrections.
- device: mps (override 2: cuda > mps > cpu; inputs moved to device, .cpu()
  before reading probs).
- note: my first check-script version had a column-naming bug (KeyError
  'drone_conf'); fixed the check script, not the data (1 attempt).

## Task 5 - step3_embed.py
- status: PASS
- command: `../.venv/bin/python step3_embed.py` then check script
- output:
  ```
  device: mps
  embedded 200 of 200
  embeddings shape: (200, 384)
  shape=(200, 384) dtype=float32 norm range=(1.000000, 1.000000)
  TASK5 CHECK PASSED
  ```
- check: float32, shape (200, 384), all row norms 1.0 (atol 1e-5), ids 0..199.
- notes: DINOv2 weights (84.2 MB) downloaded from dl.fbaipublicfiles.com;
  xFormers warnings are benign. Table sorted by id, masked crops used.

## Task 6 - step4_cluster.py
- status: PASS
- command: `../.venv/bin/python step4_cluster.py` (twice) then check script
- output:
  ```
  rows: 200
  clusters: [0, 1, 2, 3, 4]
  cluster sizes: {0: 49, 1: 44, 2: 58, 3: 33, 4: 16}
  outliers (cluster -1): 0
  cluster labels identical between runs: True
  x,y identical between runs: True
  TASK6 CHECK PASSED
  ```
- determinism (override 5): compared cluster labels between two runs (not file
  bytes); identical. x,y also identical (atol 1e-8).
- notes: umap/sklearn FutureWarnings (compatibility_layout, copy default) are
  benign; kept spec code unchanged.

## Task 7 - analysis.py
- status: PASS
- command: check script importing analysis.py
- output:
  ```
  self-similarity min=1.000000 max=1.000000
  bridges: 17
  path cluster 0->1: len=8 endpoints ok=True
  TASK7 CHECK PASSED
  ```
- check: similarity_to(self) == 1.0 for all 200 (atol 1e-5); bridge_ids and
  path_between run; path endpoints correct.
## Task 8 - app.py with map only
- status: PASS
- command: AppTest script (streamlit.testing.v1.AppTest)
- output:
  ```
  titles: ['Drone Dataset Explorer']
  markdown: ['selected: 0 objects']
  TASK8 CHECK PASSED (app loads, map renders; lasso not simulatable in AppTest)
  ```
- fix attempt 1: px.scatter color= argument conflicted with the dataset column
  named "color" (plotly NameError). Fixed by putting the chosen color column
  into a temp column "_color_by_" before plotting (1 attempt; works for every
  color_by choice, spec intent preserved).
- NOT verifiable headlessly: lasso/box selection interaction (needs a browser).

## Task 9 - app.py filters
- status: pending

## Task 9 - app.py filters
- status: PASS
- command: AppTest script (sets f_size multiselect)
- output:
  ```
  all: shown: 200 / 200 | clusters: 5 | outliers: 0
  size=small: shown: 38 / 200 | clusters: 4 | outliers: 0
  TASK9 CHECK PASSED
  ```
- check: counts line matches pandas-computed filter (38 small objects); counts
  change when a filter is set. Filters AND-combined, empty = all.

## Task 10 - app.py Gallery tab
- status: PASS
- command: AppTest script (injects session_state["selected"] = [0, 1, 2])
- output:
  ```
  images: 3
  radio: ['context crop']
  selectbox page: [1, 'cluster']
  TASK10 CHECK PASSED (3 selected images render)
  ```
- check: with 3 objects selected, exactly 3 images render; crop mode radio and
  page selectbox present. 6/row, 60/page pagination in code.
- also replaced deprecated use_container_width with width="stretch" (streamlit
  1.68 deprecation warning), rechecked clean.

## Task 11 - app.py radius tool
- status: PASS
- command: AppTest script (anchor=cluster 0, thresholds 0.5/0.9, modes, empty selection)
- output:
  ```
  inside at 0.5: 200, at 0.9: 141
  keep: shown: 141 / 200 | clusters: 4 | outliers: 0
  remove: shown: 59 / 200 | clusters: 4 | outliers: 0
  info: ["Radius anchor is 'current selection' but nothing is selected; radius filter skipped."]
  TASK11 CHECK PASSED
  ```
- check: higher threshold -> fewer inside (200 -> 141); keep/remove modes give
  complementary shown counts; similarity computed on ALL objects then filtered.
- override 4: anchor "current selection" with nothing selected -> filter skipped
  and an info message shown (verified).

## Task 12 - app.py outliers, bridges, path
- status: PASS
- command: AppTest script (checkboxes, path selectboxes)
- output:
  ```
  only outliers: shown: 0 / 200 | clusters: 0 | outliers: 0
  only bridges: shown: 17 / 200 | clusters: 4 | outliers: 0
  path: ['path: 8 objects, cluster 0 -> 1']
  total images rendered: 68 (gallery 60 + path 8)
  TASK12 CHECK PASSED
  ```
- check: only-outliers shows 0 (fake data has none) without crashing; only-bridges
  shows 17 (matches analysis.bridge_ids); path renders a chain of 8 thumbnails;
  same-cluster pick shows "Pick two different clusters." Bridges/similarity
  computed on ALL objects, then filtered for display.

## Task 13 - app.py Charts, Edit, download
- status: PASS
- command: AppTest script (select [0,1], save drone_type=quadcopter, restart)
- output:
  ```
  corrections file: [{'id': '0', 'column': 'drone_type', 'value': 'quadcopter'}, {'id': '1', ...}]
  restart: id0 drone_type = quadcopter | id2 = unsure
  charts rendered: True
  download button present: True
  TASK13 CHECK PASSED
  ```
- check: correction appended to data/corrections.csv; survives restart (fresh
  AppTest + reload applies it over the table; untouched id2 stays "unsure");
  st.cache_data.clear() called after save; charts (4 bars + cluster x size heat)
  and CSV download button render. Test corrections.csv removed afterwards.

## Final run - full pipeline from empty data folder
- command: `rm -rf data && python make_fake_data.py && python step1_extract.py &&
  python step2_attributes.py && python step3_embed.py && python step4_cluster.py`
- output (abridged): 200 images; 200 objects / 0 skipped / 400 crops; colors
  200/200 match; position {flying:165, unsure:35}; embeddings (200, 384);
  clusters [0,1,2,3,4] sizes {0:49, 1:44, 2:58, 3:33, 4:16}, outliers 0.
  Identical to the first pipeline run (determinism holds end to end).
- app: `streamlit run app.py --server.headless true` -> /_stcore/health 200,
  page 200, no errors in server log. Server stopped after check.

## Could NOT verify (headless limits)
- Lasso / box / point selection on the map: streamlit.testing.v1.AppTest cannot
  simulate plotly selection events; the selection code path was exercised only
  via injected st.session_state["selected"]. Needs a browser to confirm.
- Visual appearance: crop images, map layout, chart look, gallery thumbnails,
  heat table, path thumbnails — rendered without errors in AppTest (element
  counts checked) but not eyeballed.
- Download button click (file contents of shown_objects.csv): button present;
  the CSV payload itself (view.to_csv) not downloaded headlessly.
- Real-browser interactions: clear-selection button, sliders, multiselects were
  driven via AppTest, not a real browser.

## Overrides applied (from the task message)
1. Fake data segmentation follows the drone shape (2 arm polygons + 4 circle
   polygons); image drawn from the same polygons; bbox/area derived from
   annToMask so they match exactly. Verified: 0 area/bbox mismatches, 0
   rectangle-like masks.
2. Device: cuda > mps > cpu in step2/step3; models and inputs moved to device;
   .cpu() before numpy/probs. Ran on mps.
3. step1 stops with a message if data/corrections.csv exists; never deletes it.
   Verified with a dummy file (exit 1, file kept).
4. Radius anchor "current selection" with nothing selected: filter skipped and
   an info message shown. Verified via AppTest.
5. step4 determinism checked by comparing cluster labels between two runs
   (not file bytes): identical.

## Build notes
- Python 3.11.15 venv via uv; 67 packages from requirements.txt.
- pandas 3.1.2 / plotly 7.2 / streamlit 1.68: plotly's color= argument collides
  with the dataset column named "color"; fixed with a temp column (see Task 8).
- No task required stopping; no downloads failed. One check-script bug (Task 4)
  and one app bug (Task 8) fixed within the attempt limit.

## Real dataset run - drone_random_5pc (YOLO -> COCO)
- convert_to_coco.py added (spec §9): YOLO bbox labels -> COCO rectangle
  polygons; images copied to data/images (449 MB, 4174 images 640x640).
- conversion: 4174 images, 4290 annotations (some images have multiple drones),
  0 skipped. Fake data replaced (data/ is regenerable test scaffolding).
- pipeline steps 1-4 running on the real data.

## Real dataset results - drone_random_5pc (final)
- pipeline exit=0; detached run_pipeline.sh wrote pipeline.done.
- objects: 4290 (from 4174 images), crops: 8580, embeddings (4290, 384)
  float32 unit-norm.
- clusters: 32 (0..31) + 1071 outliers (25% noise at min_cluster_size=15;
  sizes range 16..1022). x,y present.
- CLIP guesses: position {flying 2847, ground 772, unsure 671};
  type {unsure 2839, quadcopter 670, hexacopter 396, fixed-wing 277,
  helicopter 108}. Noisy on small drones - Edit tab is the fix path.
- app loads on real data: health 200, zero errors in log.
