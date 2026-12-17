"""Live custom clustering: replace the pipeline's HDBSCAN clusters with
user-chosen k-means groups over the embeddings.

The 2D map is a UMAP projection of the embeddings, which is independent of the
cluster labels — so changing the group count recolours the map rather than
moving points. The existing x/y are reused (a fresh UMAP run would be a no-op).

Depends on: streamlit, sklearn, numpy. No other v2 modules (clean leaf).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans

DEFAULT_N = 10
MAX_N = 100
SEED = 42  # fixed -> deterministic, reproducible grouping


@st.cache_data(show_spinner="Clustering embeddings…")
def kmeans_labels(_emb: np.ndarray, n_groups: int, seed: int = SEED) -> np.ndarray:
    """k-means group labels (0..n_groups-1), one per embedding row.

    n_groups is clamped into [1, n]; a fixed seed + n_init makes it stable."""
    n = len(_emb)
    k = int(max(1, min(n_groups, n)))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    return km.fit_predict(_emb).astype(int)


def apply(df_all: pd.DataFrame, emb: np.ndarray) -> pd.DataFrame:
    """Draw the sidebar control; return df_all with `cluster` replaced when
    custom clustering is on, otherwise the input unchanged."""
    on = st.sidebar.toggle(
        "Custom clustering", value=False,
        help="Re-cluster the embeddings with k-means instead of the pipeline's "
             "HDBSCAN clusters. The 2D map is the embedding projection, so points "
             "keep their positions; the groups show as a recolour.")
    if not on:
        return df_all
    n = st.sidebar.number_input("Number of groups", min_value=2, max_value=MAX_N,
                                value=DEFAULT_N, step=1)
    out = df_all.copy()
    out["cluster"] = kmeans_labels(emb, int(n))
    return out
