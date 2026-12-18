"""Dataset loading: real artifacts with corrections, or a labeled
placeholder when the pipeline has not run yet.

Depends on: constants.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import constants as C
from . import fiftyone as fo_src


def brain_name() -> str | None:
    """FiftyOne brain/dataset name from env (FIFTYONE_BRAIN) or a
    `--fiftyone <name>` arg forwarded after `streamlit run ... --`."""
    name = os.environ.get("FIFTYONE_BRAIN")
    if name:
        return name
    if "--fiftyone" in sys.argv:
        i = sys.argv.index("--fiftyone")
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def _placeholder_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Synthetic stand-in when pipeline artifacts are absent (seed fixed)."""
    rng = np.random.default_rng(42)
    n_clusters = 7
    n = 600
    # Centers drawn in a shared 8-d subspace so clusters touch in k-NN space
    # (independent Gaussians in 384-d would be near-orthogonal and disconnected).
    proj = rng.normal(size=(8, 384)) / np.sqrt(8)
    centers = rng.normal(size=(n_clusters, 8)) @ proj * 0.5
    labels = rng.integers(0, n_clusters, size=n)
    emb = centers[labels] + rng.normal(scale=1.2, size=(n, 384))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    per = -(-n // n_clusters)  # ceil so the concat covers at least n rows
    xs = np.concatenate([
        rng.normal(loc=c * 8, scale=2.0, size=(per,))
        for c in range(n_clusters)
    ])[:n] + rng.normal(scale=1.5, size=n)
    ys = rng.normal(scale=4.0, size=n)

    drone_types = rng.choice(["quadcopter", "fixed-wing", "hexacopter", "helicopter", "unsure"],
                             size=n, p=[0.45, 0.2, 0.1, 0.1, 0.15])
    positions = rng.choice(["ground", "flying", "unsure"], size=n, p=[0.35, 0.55, 0.1])
    sizes = rng.choice(["small", "medium", "large"], size=n, p=[0.5, 0.35, 0.15])
    colors = rng.choice(["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple"],
                        size=n, p=[0.25, 0.15, 0.15, 0.08, 0.08, 0.07, 0.1, 0.1, 0.02])
    clusters = np.where(rng.random(n) < 0.08, -1, labels)

    img_names = [f"ph_{i:05d}.jpg" for i in range(n)]
    df = pd.DataFrame({
        "id": np.arange(n),
        "image_file": img_names,
        "category": "drone",
        "bbox_x": rng.integers(0, 800, size=n),
        "bbox_y": rng.integers(0, 600, size=n),
        "bbox_w": rng.integers(10, 120, size=n),
        "bbox_h": rng.integers(10, 120, size=n),
        "area_px": rng.integers(200, 20_000, size=n),
        "area_frac": rng.random(n) * 0.05,
        "size": sizes,
        "context_path": [f"crops/context/{f}" for f in img_names],
        "masked_path": [f"crops/masked/{f}" for f in img_names],
        "color": colors,
        "brightness": rng.uniform(30, 230, size=n),
        "sharpness": rng.uniform(5, 400, size=n),
        "position": positions,
        "position_conf": rng.uniform(0.3, 1.0, size=n),
        "drone_type": drone_types,
        "type_conf": rng.uniform(0.3, 1.0, size=n),
        "cluster": clusters,
        "excluded": "no",
        "x": xs.astype(float),
        "y": ys.astype(float),
    })
    return df, emb.astype(np.float32)


def validate_alignment(df: pd.DataFrame, emb: np.ndarray) -> None:
    """Fail loudly if the row-number == id contract is broken: row i of the
    table must be object id i, and embeddings must have one row per object.
    A silent violation corrupts the map, gallery indexing and similarity."""
    if len(df) and "id" in df.columns:
        ids = df["id"].to_numpy()
        if not (ids == np.arange(len(df))).all():
            raise ValueError(
                "objects table is not id-sorted: row i must be object id i "
                "(fix the table; the app will not guess a mapping)")
    if emb.shape[0] != len(df):
        raise ValueError(
            f"embeddings have {emb.shape[0]} rows but the table has {len(df)}; "
            "row i of embeddings.npy must be object id i")


def _apply_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """Overlay data/corrections.csv (id, column, value rows) onto a copy of
    df. Missing/unreadable file -> df unchanged (with an "excluded" column
    guaranteed to exist)."""
    if not C.CORRECTIONS_CSV.exists():
        df = df.copy()
        if "excluded" not in df.columns:
            df["excluded"] = "no"
        return df
    try:
        corr = pd.read_csv(C.CORRECTIONS_CSV, dtype={"id": int, "column": str, "value": str})
    except Exception:
        return df
    df = df.copy()
    for _, row in corr.iterrows():
        oid, col, val = int(row["id"]), str(row["column"]), str(row["value"])
        if col == "excluded":
            if "excluded" not in df.columns:
                df["excluded"] = "no"
            if 0 <= oid < len(df):
                df.loc[df["id"] == oid, "excluded"] = val
        elif col in df.columns and 0 <= oid < len(df):
            df.loc[df["id"] == oid, col] = val
    if "excluded" not in df.columns:
        df["excluded"] = "no"
    return df


@st.cache_data(show_spinner="Loading dataset…")
def load_data() -> tuple[pd.DataFrame, np.ndarray, bool]:
    """Returns (table with corrections applied, embeddings, is_placeholder)."""
    if C.OBJECTS_PARQUET.exists():
        df = pd.read_parquet(C.OBJECTS_PARQUET).reset_index(drop=True)
        df = _apply_corrections(df)
        # Optional FiftyOne source (env FIFTYONE_BRAIN or --fiftyone <name>):
        # if it aligns to every object, use it instead of recomputing/np.load.
        brain = brain_name()
        if brain and "image_file" in df.columns:
            emb_fo, reason = fo_src.load_embeddings(df, brain)
            if emb_fo is not None:
                validate_alignment(df, emb_fo)
                return df, emb_fo, False
            st.warning(f"FIFTYONE_BRAIN={brain!r}: {reason} — "
                       "falling back to data/embeddings.npy.")
        emb_path = C.EMBEDDINGS_NPY if C.EMBEDDINGS_NPY.exists() else None
        if emb_path is not None:
            emb = np.load(emb_path).astype(np.float32)
        else:  # parquet without embeddings: identity fallback keeps UI functional
            emb = np.eye(len(df), dtype=np.float32)
        validate_alignment(df, emb)
        return df, emb, False
    df, emb = _placeholder_data()
    validate_alignment(df, emb)
    return df, emb, True