"""Problems tab: two data-quality views.

1. High-similarity pairs: object pairs with cosine similarity > 0.98 in
   embedding space (near-duplicates; may be within or across clusters).
2. Label outliers (when the table has a `drone_type` column): objects whose
   drone_type differs from at least 8 of their 10 nearest neighbours.
   Neighbours labelled "unsure" are ignored in the comparison, and objects
   whose own drone_type is "unsure" are not flagged.

Both are cached (keyed on the embeddings). Depends on: thumbs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors

from .. import thumbs

SIM_THRESHOLD = 0.98   # user-specified: pairs above this cosine similarity
NN_K = 10              # user-specified: nearest-neighbour count
MIN_DIFFER = 8         # user-specified: >= 8 of NN_K must disagree
PAIR_CAP = 50          # display caps (computation covers all objects)
FLAG_CAP = 50


@st.cache_data(show_spinner=False)
def similar_pairs(_emb: np.ndarray, threshold: float = SIM_THRESHOLD) -> list:
    """All (i, j, sim) pairs with i < j and cosine similarity > threshold,
    sorted by descending similarity. Embeddings are unit-normalised, so the
    dot product is the cosine."""
    sim = _emb @ _emb.T
    rows, cols = np.nonzero(np.triu(sim > threshold, k=1))
    sims = sim[rows, cols]
    order = np.argsort(-sims)
    return [(int(rows[o]), int(cols[o]), float(sims[o])) for o in order]


@st.cache_data(show_spinner=False)
def type_outliers(_emb: np.ndarray, _types: tuple, k: int = NN_K,
                  min_differ: int = MIN_DIFFER) -> list:
    """Object ids whose drone_type disagrees with >= min_differ of their k
    nearest neighbours. "unsure" neighbours are ignored; "unsure" objects are
    skipped (no reliable reference label)."""
    n = len(_emb)
    if n == 0:
        return []
    types = list(_types)
    nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric="cosine").fit(_emb)
    _, idx = nn.kneighbors(_emb)
    flags = []
    for i in range(n):
        t = types[i]
        if t == "unsure":
            continue
        differ = sum(1 for j in idx[i, 1:k + 1]
                     if types[j] != "unsure" and types[j] != t)
        if differ >= min_differ:
            flags.append(int(i))
    return flags


def _thumb_strip(df_by_id, ids, cap):
    """Rows of 5 context-crop thumbnails for the given ids (capped)."""
    for row_start in range(0, min(len(ids), cap), 5):
        cols = st.columns(5)
        for col, oid in zip(cols, ids[row_start:row_start + 5]):
            col.image(thumbs.get_thumb(df_by_id.loc[int(oid)], "context"),
                      use_container_width=True)
            col.caption(f"id {int(oid)}")


def render(df_all: pd.DataFrame, emb: np.ndarray) -> None:
    """High-similarity pairs section + drone_type label-outlier section."""
    if len(df_all) == 0:
        st.info("No objects to inspect.")
        return
    df_by_id = df_all.set_index("id")
    cluster_of = df_all.set_index("id")["cluster"]

    st.subheader(f"High-similarity pairs (cosine > {SIM_THRESHOLD})")
    pairs = similar_pairs(emb)
    st.caption(f"{len(pairs)} pair(s) above {SIM_THRESHOLD} "
               f"(showing up to {PAIR_CAP}). Near-duplicates in embedding space.")
    if not pairs:
        st.success("No pairs above the threshold.")
    for a, b, s in pairs[:PAIR_CAP]:
        c1, c2, c3 = st.columns([1, 1, 5])
        c1.image(thumbs.get_thumb(df_by_id.loc[a], "context"),
                 use_container_width=True)
        c2.image(thumbs.get_thumb(df_by_id.loc[b], "context"),
                 use_container_width=True)
        c3.write(f"id **{a}** (cluster {int(cluster_of.loc[a])}) ↔ id **{b}** "
                 f"(cluster {int(cluster_of.loc[b])}) · sim **{s:.3f}**")

    st.divider()
    if "drone_type" not in df_all.columns:
        st.caption("Label-outlier view skipped: this dataset has no "
                   "`drone_type` column.")
        return
    st.subheader(f"drone_type disagrees with neighbours (≥ {MIN_DIFFER} of {NN_K})")
    flags = type_outliers(emb, tuple(df_all["drone_type"].tolist()))
    st.caption(f"{len(flags)} object(s) whose drone_type differs from at least "
               f"{MIN_DIFFER} of their {NN_K} nearest neighbours "
               f"(showing up to {FLAG_CAP}). \"unsure\" neighbours ignored.")
    if not flags:
        st.success("No drone_type outliers.")
    else:
        _thumb_strip(df_by_id, flags, FLAG_CAP)
