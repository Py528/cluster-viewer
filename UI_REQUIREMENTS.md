# UI Requirements — Drone Dataset Explorer

Self-contained spec for building a new UI on top of the existing pipeline.
Only verified-working behavior is listed as required. Everything below was
validated on the fake-data build (all 13 spec tasks); the real dataset
(`drone_random_5pc`, 4,174 images / 4,290 objects) uses the same contract.

---

## 1. Data the UI consumes (read-only; produced by the pipeline)

### `data/objects.parquet` — one row per drone object (not per image)

| column | type | meaning |
|---|---|---|
| `id` | int | 0-based; **also the row index in embeddings.npy** |
| `image_file` | str | filename inside `data/images` |
| `category` | str | always `"drone"` here |
| `bbox_x,bbox_y,bbox_w,bbox_h` | int | box in pixels (on the original image) |
| `area_px` | int | mask pixel count |
| `area_frac` | float | area_px / image pixels |
| `size` | str | `small` / `medium` / `large` (thresholds: <32*32, <96*96, else large) |
| `context_path` | str | crop **with** background (sky/ground) — use for ground-vs-flying |
| `masked_path` | str | crop with background painted gray `(127,127,127)` — use for color/clustering |
| `color` | str | black/white/gray/red/orange/yellow/green/blue/purple |
| `brightness` | float | 0–255 |
| `sharpness` | float | variance of Laplacian; higher = sharper |
| `position` | str | `ground` / `flying` / `unsure` |
| `position_conf` | float | 0–1 |
| `drone_type` | str | quadcopter/fixed-wing/hexacopter/helicopter/unsure |
| `type_conf` | float | 0–1 |
| `cluster` | int | **-1 = noise/outlier** |
| `x`,`y` | float | 2D map position (UMAP, cosine) |

### `data/embeddings.npy`
float32, shape `(N, 384)`, every row unit-length. Row `i` ↔ object `id == i`.
DINOv2 (ViT-S/14) on masked crops.

### `data/corrections.csv`
Header `id,column,value`; one row per saved correction. Written by the Edit
feature; applied over the table on every load.

### `data/images/`
Original full images, for the "full image with box" gallery view.

> ⚠️ **id stability:** ids come from row order. If the pipeline re-runs on
> different data, ids shift — `corrections.csv` must be cleared (step1 refuses
> to run while corrections.csv exists). Treat ids as ephemeral per-dataset.

---

## 2. Computation building blocks (implemented in `analysis.py`)

```python
similarity_to(emb, anchor_ids) -> np.ndarray
    # cosine similarity of every object to the mean+normalized anchor vector;
    # higher = closer. Values roughly in [-1, 1].

bridge_ids(emb, clusters, k=10) -> list[int]
    # objects whose k-NN neighborhood (cosine) spans >= 2 distinct clusters
    # (ignoring -1 noise)

path_between(emb, start, end, k=10) -> list[int]
    # k-NN graph (mode="distance", cosine) + Dijkstra; [] if unreachable
```

**Exact semantics the UI must preserve:**
- **Radius "inside"** = `similarity >= threshold`. Similarity/bridges/paths are
  computed on **ALL** objects first, then filtered for display. Never filter
  before computing.
- **Path endpoints**: for each chosen cluster, the object with the **highest
  `similarity_to`** to that cluster is the start/end.
- **Bridges**: k-NN (`k=10`, cosine) over all embeddings; an object is a bridge
  if its neighborhood contains ≥2 distinct clusters (ignoring `-1`).

---

## 3. Feature requirements (all verified working)

### Filters (sidebar, AND-combined; empty selection = "all")
- Multiselects: `category`, `drone_type`, `position`, `size`, `color`, `cluster`
- Range sliders: `brightness`, `sharpness`
- "Color map by" selector: `cluster`, `drone_type`, `position`, `size`, `color`, `category`
- Counters: shown / total, #clusters, #outliers

### Radius tool (headline feature)
- Anchor: `none` | `current selection` | a cluster number
- Similarity threshold slider 0.0–1.0 (default 0.7)
- Mode: `keep inside` | `remove inside`
- Text: "N objects are inside the radius"
- **Edge case:** anchor = `current selection` with nothing selected → **skip the
  filter and show a message** (no crash, no silent zero).
- Verified behavior: higher threshold ⇒ fewer inside (200 → 141 on test data);
  keep/remove modes give complementary shown counts.

### Map
- 2D scatter (`x` vs `y`), colored by the chosen column, WebGL rendering
- Selection modes: **point / box / lasso**; selection feeds the radius anchor,
  gallery, and edit tab
- "Clear selection" control

### Gallery
- Thumbnails of selected objects (or all shown objects if nothing selected)
- 6 per row, 60 per page
- Caption: `id | drone_type | cluster | similarity`
- Toggle crop view: context crop / masked crop / full image with bbox drawn

### Charts
- Bar charts of counts for `size`, `color`, `position`, `drone_type`
- One heat table: cluster (rows) × size (columns)

### Path
- Pick cluster A and cluster B → chain of thumbnails from A to B
- Unreachable → "no path found"; same cluster → "pick two different clusters"

### Edit / corrections
- For selected objects: choose new `drone_type` / `position` / `color`
- "Save correction" appends `id,column,value` rows to `data/corrections.csv`
- Corrections applied over the table on every load; cache cleared after save
- Verified: a correction survives an app restart

### Download
- CSV of the currently shown objects

---

## 4. Polish / UX requirements

- **Layout:** filters in a collapsible sidebar; map dominant; tabbed or
  panelled Gallery / Charts / Path / Edit.
- **Live counts** update as filters change (shown/total, inside-radius).
- **Selection state visible:** count of selected objects; one-click clear.
- **Empty states everywhere:** no selection, no path, everything filtered out →
  friendly message, never a blank panel or crash.
- **Caching:** table + embeddings are static per run; do not recompute
  similarity on every slider tick (precompute / memoize).
- **Perf guard:** above ~50k objects, plot a random sample of 20k for the map
  but keep filtering/computing on all objects.
- **Determinism:** seeds fixed (UMAP `random_state=42`); pipeline re-runs
  reproduce identical cluster labels.
- **Accessibility:** keyboard-reachable controls, readable captions,
  colorblind-safe map palette.

---

## 5. Constraints & gotchas

- **Allowed libraries** (spec §2): streamlit, plotly, pandas, pyarrow, numpy,
  scipy, scikit-learn, umap-learn, opencv-python, pillow, pycocotools, torch,
  torchvision, open_clip_torch. A non-Streamlit UI needs at minimum
  pandas/numpy + an image-capable chart lib + PIL for thumbnails.
- **Plotly gotcha:** the dataset has a column literally named `color`, which
  collides with plotly's `color=` argument — copy the chosen column into a
  temp name before plotting.
- **Two crops, distinct roles:** context crop → position (ground vs flying);
  masked crop → color, clustering, embeddings. Never swap them.
- **Device:** pipeline uses cuda > mps > cpu; irrelevant to the UI (it only
  reads artifacts).
- **Corrections:** id-keyed and ephemeral; clear on dataset change.

---

## 6. Verified vs. not verified

**Verified working** (fake-data build, all 13 tasks, committed):
filters + counts, radius tool (incl. empty-selection edge case), bridges,
paths, gallery pagination + crop toggle, charts, edit/corrections persistence,
download, selection logic, determinism of clustering.

**Not verified headlessly** (need a real browser — re-test in the new UI):
- lasso / box / point selection interaction on the map
- visual appearance (thumbnails, map layout, charts, heat table)
- download button file contents