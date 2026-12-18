"""Sphinx configuration for the cluster-viewer documentation.

Build from the repo root:

    dataset_explorer/.venv/bin/sphinx-build -b html docs docs/_build/html

or (if sphinx is on PATH): make -C docs html
"""
import os
import sys

# Make the app importable for autodoc (modules are imported as `v2.*`,
# `analysis`, `step1_extract`, ... from dataset_explorer/).
sys.path.insert(0, os.path.abspath("../dataset_explorer"))

# streamlit prints "No runtime found" warnings when its cache decorators are
# imported outside a running app (i.e. during this build). streamlit's logger
# resets levels on creation, so use its own API to silence them.
import logging
from streamlit.logger import set_log_level as _st_set_log_level
_st_set_log_level(logging.ERROR)

project = "cluster-viewer"
copyright = "2026, Py528"
author = "Py528"
release = "1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
]

templates_path = ["_templates"]
exclude_patterns = ["_build"]

html_theme = "alabaster"
html_static_path = ["_static"]

autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": None,
    "undoc-members": None,
    "show-inheritance": True,
}
