# Embedding Cluster Explorer

A Streamlit explorer for object-detection datasets: it extracts every annotated
object, embeds it (DINOv2), clusters it (UMAP + HDBSCAN) and serves an
interactive UI — 2D embedding map with lasso/box selection, cluster tools,
thumbnail gallery, attribute charts, embedding-graph path analysis, in-app
label corrections and COCO/CSV export.

The app is schema-driven: it needs only `id`, `cluster` and 2D map coordinates
plus an embedding matrix, and it auto-discovers whatever attribute columns the
dataset has — so it works with any detection dataset, not just drones (the
bundled example pipeline is drone detection).

## What it does

- **Pipeline** (`run_pipeline.sh`): COCO masks -> context + masked crops -> DINOv2 embeddings -> UMAP 2D map + HDBSCAN clusters. Deterministic (fixed seeds).
- **2D embedding map** (Plotly) with point / box / lasso selection; selection feeds the gallery and the edit tab.
- **Cluster tools** — centroid click selects a whole cluster, live custom k-means, auto-spread to de-overlap clusters, radius keep/remove filter.
- **Gallery** — thumbnails of the selection with crop modes (context / masked / full image), degrading to placeholders when images are absent.
- **Path analysis** — k-NN + Dijkstra chain of objects between two clusters; bridge/outlier views.
- **Edit / corrections** — batch attribute fixes (selection or whole cluster), excluded flag, undo stack; corrections persist in `data/corrections.csv`.
- **Export** — CSV of shown objects, or COCO JSON with original masks + corrected attributes.
- **`3d` branch** — a PCA-3D embedding map with a freehand lasso implemented as a custom Streamlit component.

## Stack

Python 3.10+, Streamlit, Plotly, pandas/pyarrow, scikit-learn, UMAP, OpenCV,
DINOv2 (torch), OpenCLIP. The UI is split into single-concern modules under
`drone_explorer/v2/` (pure components are unit-testable without Streamlit).

## Quick start

```zsh
cd drone_explorer
python -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
./run_pipeline.sh               # steps 1-4, logs to pipeline.log
../.venv/bin/streamlit run app_v2.py --server.port 8502
```

Open http://localhost:8502. With no real artifacts the app shows a
clearly-labeled placeholder dataset so every view stays browsable. For real
data, drop images in `data/images` and a COCO file at `data/annotations.json`,
then run the pipeline.

## Docs

- `drone_explorer/README.md` — run instructions, pipeline, config, demo script, dataset schema, known limitations.

## Testing

```zsh
../.venv/bin/python tests/test_v2_components.py   # pure units + AppTest smoke
../.venv/bin/python tests/test_super_config.py    # config merge robustness
```

A Playwright browser-regression suite for the map lives in
`tests/browser_regression.py` (needs the app running on 8502).

## Notes

- `data/` and the raw dataset folder are git-ignored — a fresh clone starts in
  placeholder mode until you run the pipeline or copy artifacts over.
- Escape does not clear the selection (Streamlit blocks page-level key
  events); use the Clear selection button.
- Overview / Path / Problems tabs are dataset-wide summaries, not scoped to
  the current filters.