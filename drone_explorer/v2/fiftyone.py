"""Optional FiftyOne embedding source.

Lets the app take embeddings from a FiftyOne dataset/brain instead of
recomputing with DINOv2 (step3). fiftyone is NOT a hard dependency: if it is
not installed, or the brain can't be read, the caller falls back to
data/embeddings.npy.

The join is on image basename: our objects.parquet `image_file` <-> FiftyOne
sample `filepath`. Each object inherits its image's embedding. The pure core
(`align_vectors`) is unit-testable without fiftyone.

Depends on: numpy, pathlib. fiftyone only inside load_embeddings().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _basename(p) -> str:
    """Filename part of a path (the join key on both sides)."""
    return Path(str(p)).name


def align_vectors(image_files, vec_by_basename: dict) -> np.ndarray | None:
    """Pure join: (n, D) matrix in df order, or None if ANY image_file has no
    match (a partial match would silently misalign the map, so we refuse)."""
    rows = []
    for f in image_files:
        v = vec_by_basename.get(_basename(f))
        if v is None:
            return None
        rows.append(np.asarray(v, dtype=np.float32))
    return np.stack(rows)


def load_embeddings(df, name: str):
    """Return (matrix_or_None, reason). matrix is (len(df), D) aligned to df
    rows via image basename; reason explains a None."""
    try:
        import fiftyone as fo
    except Exception as e:  # not installed
        return None, f"fiftyone not available ({e.__class__.__name__})"
    try:
        dataset = fo.load_dataset(name)
    except Exception as e:
        return None, f"could not load FiftyOne dataset/brain {name!r}: {e}"
    try:
        vecs = dataset.values("embedding")
        files = dataset.values("filepath")
    except Exception as e:
        return None, f"dataset {name!r} has no usable embedding/filepath fields: {e}"
    by_base: dict = {}
    for f, v in zip(files, vecs):
        if v is not None:
            by_base[_basename(f)] = v
    if not by_base:
        return None, f"dataset {name!r} has no embeddings"
    mat = align_vectors(df["image_file"].tolist(), by_base)
    if mat is None:
        return None, (f"not every object image_file matched a {name!r} sample "
                      "basename")
    return mat, ""