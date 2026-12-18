# Drone Dataset Explorer

Interactive explorer for drone-detection image datasets. Point it at a COCO-annotated folder of drone images and it extracts every object, embeds it with DINOv2, clusters it with UMAP + HDBSCAN, and serves a Streamlit UI where you can lasso the 2D embedding map, filter by attributes, trace paths between clusters, correct mislabeled objects in-app, and export clean COCO/CSV.

Built as a dataset-triage tool: the CLIP zero-shot labels are noisy on small drones, so the Edit tab lets a human fix them and the corrections persist back into the table.

## What it does

- **Pipeline** (`run_pipeline.sh`): COCO masks -> context + masked crops -> DINOv2 embeddings -> UMAP 2D map + HDBSCAN clusters. Deterministic (fixed seeds, verified across runs).
- **2D embedding map** (Plotly WebGL) with point / box / lasso selection. Selection feeds the gallery, the radius anchor, and the edit tab.
- **Radius tool** - anchor on a cluster or the current selection, keep or remove everything inside a cosine-similarity threshold.
- **Cluster tools** - click a centroid to select a whole cluster, live custom k-means with a user-chosen group count, auto-spread to de-overlap clusters.
- **Gallery** - thumbnails of the selection with a crop toggle: context crop, masked crop, or full image with the COCO mask outline.
- **Path analysis** - pick two clusters, get the k-NN + Dijkstra chain of objects between them.
- **Bridge / outlier views** - objects whose neighborhood spans multiple clusters, and cluster == -1 noise.
- **Edit / corrections** - batch attribute fixes (selection or whole cluster), an excluded flag, an undo stack. Corrections append to `data/corrections.csv` and survive restarts.
- **Export** - CSV of the shown objects, or COCO JSON with original masks plus corrected attributes.
- **`3d` branch** - a PCA-3D embedding map with a freehand lasso implemented as a custom Streamlit component.

## Stack

Python 3.10+, Streamlit, Plotly, pandas/pyarrow, scikit-learn, UMAP, OpenCV, DINOv2 (torch), OpenCLIP. The v2 UI is split into single-concern modules under `drone_explorer/v2/`.

## Quick start

```zsh
cd drone_explorer
python -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
python make_fake_data.py        # regenerable test dataset (200 fake drones)
./run_pipeline.sh               # steps 1-4, logs to pipeline.log
../.venv/bin/streamlit run app_v2.py --server.port 8502
```

Open http://localhost:8502. With no real artifacts the app shows a clearly-labeled placeholder dataset so every view stays browsable. For real data, drop images in `data/images` and a COCO file at `data/annotations.json`, then run the pipeline (see `cluster_viewer.md` section 9 for YOLO/mask-PNG conversion).

## Docs

- `drone_explorer/README.md` - run instructions, pipeline, config, demo script, known limitations.
- `BUILD_REPORT.md` - task-by-task verification log with real outputs.
- `UI_REQUIREMENTS.md` - the verified feature contract the UI must preserve.
- `cluster_viewer.md` - the original build spec.

## Testing

```zsh
../.venv/bin/python tests/test_v2_components.py   # pure units + AppTest smoke
../.venv/bin/python tests/test_super_config.py    # config merge robustness
```

A Playwright browser-regression suite for the map lives in `tests/browser_regression.py` (needs the app running on 8502).

## Limitations

- Escape does not clear the selection (Streamlit blocks page-level key events); use the Clear selection button.
- Overview / Path / Problems tabs are dataset-wide summaries, not scoped to the current filters.
- `data/` is git-ignored; a fresh clone starts in placeholder mode until you run the pipeline.