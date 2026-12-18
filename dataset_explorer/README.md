# Dataset Explorer (v2)

Interactive explorer for object-detection datasets: a 2D embedding map
(UMAP) with lasso/box selection, cluster tools, a thumbnail gallery, attribute
charts, embedding-graph path analysis, an in-app correction (edit) workflow and
COCO/CSV export.

The app is **schema-driven**: it works with any detection dataset, not just
drones. The drone pipeline in this repo is the bundled example; point the app
at any `objects.parquet` + `embeddings.npy` that follows the schema below (or
run the pipeline on your own COCO data) and the UI adapts to whatever
attribute columns exist.

`app_v2.py` is the current UI. `app.py` is the legacy single-file version
(port 8501) and is not maintained.

Every function/class is docstringed; the Sphinx API reference lives in the
repo-root `docs/` folder (build: `dataset_explorer/.venv/bin/sphinx-build -b
html docs docs/_build/html` from the repo root).

## Dataset schema

Required (the map contract — the pipeline writes these):

| Column | Meaning |
| --- | --- |
| `id` | object id; row `i` of `embeddings.npy` is object `id i` |
| `cluster` | cluster id; `-1` marks noise / outliers |
| `x`, `y` | 2D map coordinates (UMAP projection) |

Everything else is optional and auto-discovered (`v2/schema.py`):

- **Label columns** (string/categorical, ≤ 30 unique values) → sidebar
  multiselects, chart bars, overview mode columns, edit fields (known
  vocabulary when the column matches `EDITABLE_COLS`, free text otherwise).
- **`brightness` / `sharpness`** → range sliders; **`area_frac`** → min/max
  area inputs (mask pixels / image pixels, 0–1).
- **`image_file` + `context_path` / `masked_path` / bbox columns** → gallery
  thumbnails (placeholder tiles when files are missing) and the COCO export
  button (hidden without `image_file`).
- **`category`** → COCO export category name (mode of the column).

## Embeddings source

By default the app reads `data/embeddings.npy` (row `i` = object `id i`) and
never recomputes. To supply embeddings from a FiftyOne dataset/brain instead of
running DINOv2 (step3), set the name via env or a forwarded arg:

```zsh
FIFTYONE_BRAIN=my_brain .venv/bin/streamlit run app_v2.py --server.port 8502
# or: .venv/bin/streamlit run app_v2.py -- --fiftyone my_brain
```

The loader (`v2/fiftyone.py`) joins on image basename (`image_file` <->
FiftyOne `filepath`); each object inherits its image's embedding. That is only
valid when every image carries ONE object — the loader refuses datasets where
images carry several (identical vectors would cluster by image, not object;
crop embeddings from step3 are the correct per-object source). It is an
optional dependency: if fiftyone is missing, the brain can't be read, or not
every image matches, the app warns and falls back to `embeddings.npy`.

## Quick start

```zsh
cd dataset_explorer
.venv/bin/streamlit run app_v2.py --server.port 8502
```

Open http://localhost:8502. If `data/` artifacts are missing, the app shows a
clearly-labeled **placeholder dataset** so every view stays browsable — run the
pipeline (below) for the real data.

Note: `data/` is git-ignored. A fresh clone on another machine starts in
placeholder mode until you copy the artifacts over or run the pipeline there.

## Pipeline

One command runs all steps, logging to `pipeline.log` and writing a
`pipeline.done` sentinel:

```zsh
./run_pipeline.sh
```

| Step | What it does | Output |
| --- | --- | --- |
| `step1_extract.py` | Reads COCO masks, builds context + masked crops, writes the object table | `data/objects.parquet`, `data/crops/` |
| `step2_attributes.py` | Color, brightness, sharpness, position, drone type per object | columns added to `objects.parquet` |
| `step3_embed.py` | DINOv2 embeddings of the masked crops (cuda/mps/cpu) | `data/embeddings.npy` |
| `step4_cluster.py` | UMAP 2D projection + HDBSCAN clustering | `cluster`, `x`, `y` columns |

Row `i` of `embeddings.npy` is object `id i`. Do **not** re-run step1 casually:
it drops the step2–4 columns, and a full re-run can shift ids. If
`corrections.csv` must survive a re-run, pass `--remap`: step1 backs it up
(`corrections.csv.bak`) and remaps each correction id via the image+bbox key
(dropping corrections that no longer match, with a printed count). The app
asserts the contract on load (`v2/data.validate_alignment`): row `i` == id
`i`, one embedding row per object — it fails loudly rather than render a
silently misaligned map.

## Configuration

- `super_config.json` — runtime knobs (map, filters, radius, gallery, charts,
  analysis, palette). Edit any value and it applies on the next interaction;
  missing keys, wrong types and malformed JSON all fall back to defaults, so
  the app never breaks from a bad edit. Keys starting with `_` are ignored.
- `data/corrections.csv` — created on demand by the Edit tab; never deleted.
  Corrections are applied on load and excluded objects are hidden by default
  (sidebar toggle to show them).

## Testing

```zsh
.venv/bin/python tests/test_v2_components.py   # pure units + AppTest smoke
.venv/bin/python tests/test_super_config.py    # config-merge robustness
```

The Playwright map suite (`tests/browser_regression.py`) needs playwright +
system Chrome and the app already running on 8502; it is not part of the main
requirements (install it in a separate env, e.g. `pip install playwright`).

## Suggested demo script (~2 min)

1. **Filters** — sidebar: narrow `drone_type` / cluster, show the Shown counter move.
2. **Lasso** — draw a loop on the map → "N selected" caption; Gallery follows.
3. **Centroid** — enable the cluster circle (sidebar), click the × centroid → whole cluster selected. (If the × is hard to hit, the sidebar Cluster filter does the same scoping reliably.)
4. **Edit** — select a few objects, Edit tab: correct an attribute or exclude; undo stack works (LIFO).
5. **Export** — sidebar: Download shown CSV / COCO JSON.
6. **Extras** — toggles: custom k-means clustering, auto-spread, radius keep/remove filter.

## Known limitations

- Escape does not clear the selection (Streamlit blocks page-level key events);
  use the **Clear selection** button.
- Legend double-click only hides traces in the chart; the sidebar **Cluster**
  filter is what scopes every view.
- Overview / Path / Problems tabs are dataset-wide summaries by design, not
  scoped to the current filters.
- Radius circles, spread and custom clustering are default-off toggles.

## Branches

- `master` — the 2D map (this UI, as described above).
- `3d` — master + a 3D embedding map (PCA-3D) with a freehand lasso implemented
  as a custom Streamlit component (`v2/components/lasso3d`). Not merged; demo
  from `master` unless 3D is specifically requested.