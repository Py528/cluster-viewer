# Cluster Viewer

An interactive explorer for object-detection datasets. It embeds every annotated
object, clusters it in embedding space, and gives you a browser UI to inspect,
filter, correct and export the data — lasso the 2D map, jump to a cluster's
thumbnails, fix noisy labels in place, and download clean CSV/COCO.

It is **schema-driven**: the only hard requirement is `id`, `cluster` and 2D
coordinates plus an embedding matrix. Whatever attribute columns your dataset
has, the UI discovers and exposes them — so it works with any detection dataset,
not just the drone example bundled here.

![Object map](dataset_explorer/docs/screenshot.png)

## What you can do

- **Inspect** — 2D embedding map (UMAP) with point / box / lasso selection; zoom, reset, scroll.
- **Cluster** — click a centroid to select a whole cluster, live k-means re-clustering, auto-spread to de-overlap, radius keep/remove filter.
- **Browse** — thumbnail gallery of the selection with crop modes; per-attribute charts; cluster overview table.
- **Analyze** — k-NN + Dijkstra path between two clusters; bridge (ambiguous) and near-duplicate objects.
- **Correct** — batch attribute fixes and an exclude flag with an undo stack; corrections persist to `data/corrections.csv`.
- **Export** — CSV of what's shown, or COCO JSON with original masks + corrected attributes.

## Quick start

```zsh
cd dataset_explorer
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_pipeline.sh                                  # build data/ from your COCO annotations
.venv/bin/streamlit run app_v2.py --server.port 8502
```

Open <http://localhost:8502>. With no data present the app shows a clearly
labeled placeholder dataset so every view stays browsable. For real data, put
images in `dataset_explorer/data/images` and a COCO file at
`dataset_explorer/data/annotations.json`, then run the pipeline.

## How it's organized

```
dataset_explorer/
  app_v2.py            # composition entry: wires the UI together
  v2/                  # single-concern modules (pure ones unit-testable)
    data/ filters/ mapfig/ radius/ selection/ state/ ...
    tabs/              # one module per tab (Overview, Gallery, Charts, ...)
  step1..step4_*.py    # pipeline: crops -> embeddings -> clusters
  run_pipeline.sh
docs/                  # Sphinx API reference (build: sphinx-build -b html docs docs/_build/html)
```

The pipeline is deterministic (fixed seeds). The v2 UI is deliberately split so
a change to one view can't silently break another.

## More

- Full operational docs (dataset schema, pipeline steps, config knobs, demo
  script, limitations): [`dataset_explorer/README.md`](dataset_explorer/README.md).
- API reference: the Sphinx docs in [`docs/`](docs/) — build with
  `dataset_explorer/.venv/bin/sphinx-build -b html docs docs/_build/html`,
  then open `docs/_build/html/index.html`. Every function/class is
  docstringed and autodoc'ed.
- The `3d` branch adds a PCA-3D map with a freehand lasso (custom Streamlit
  component).
- Embeddings are read from `data/embeddings.npy` (never recomputed by the app);
  set `FIFTYONE_BRAIN=<name>` to pull them from a FiftyOne brain instead.

## Notes

- Tests live in `dataset_explorer/tests/` (unit + AppTest smoke, config
  robustness, and a Playwright map suite that needs a separate env).
- `data/` and the raw dataset are git-ignored — a fresh clone starts in
  placeholder mode until you run the pipeline or copy artifacts in.
- Escape does not clear the selection (Streamlit blocks page-level key events);
  use the **Clear selection** button.
- Overview / Path / Problems are dataset-wide summaries, not scoped to filters.