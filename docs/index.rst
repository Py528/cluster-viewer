cluster-viewer documentation
============================

Interactive explorer for object-detection datasets: a 2D (UMAP) embedding map
with lasso/box selection, cluster tools, a thumbnail gallery, attribute
charts, embedding-graph path analysis, an in-app correction workflow and
COCO/CSV export. The UI is schema-driven, so it works with any detection
dataset — the drone pipeline in the repo is the bundled example.

Quick start
-----------

.. code-block:: zsh

   cd dataset_explorer
   .venv/bin/pip install -r requirements.txt   # or: uv pip install --python .venv/bin/python -r requirements.txt
   .venv/bin/streamlit run app_v2.py --server.port 8502

If ``data/`` artifacts are missing the app starts in placeholder mode; run the
pipeline (``./run_pipeline.sh``) or drop in your own ``objects.parquet`` +
``embeddings.npy`` following the schema in the README.

Embeddings can also come from a FiftyOne brain instead of DINOv2:

.. code-block:: zsh

   FIFTYONE_BRAIN=my_brain .venv/bin/streamlit run app_v2.py

.. toctree::
   :maxdepth: 2
   :caption: Contents

   api

Application entry point
-----------------------

``dataset_explorer/app_v2.py`` is the Streamlit entry point: it only composes
the components in :py:mod:`v2` (all logic lives in single-concern modules).
It is not autodoc'ed because importing it would execute the Streamlit script;
read it directly for the wiring.

Pipeline scripts
----------------

The four numbered ``step*.py`` scripts are the bundled example pipeline
(COCO -> objects + crops -> attributes -> DINOv2 embeddings -> UMAP +
HDBSCAN). They are documented under :ref:`api`.

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
