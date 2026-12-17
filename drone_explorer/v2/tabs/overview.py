"""Overview tab: one row per cluster (-1 outliers last).

Each row shows the cluster's count, the most common drone_type / color / size /
position, and the 8 objects closest (cosine similarity) to the cluster's
embedding-space mean.

Depends on: analysis, thumbs. (Dataset-level summary: uses ALL objects, not the
filtered view — cluster membership does not change with filters.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import analysis, thumbs

_CLOSEST = 8
_COLS = [1.1, 0.7, 1.3, 1.1, 0.9, 0.9, 5.0]
_LABELS = ["cluster", "count", "drone_type", "color", "size", "position",
           f"{_CLOSEST} closest to cluster mean"]


def _mode(members: pd.DataFrame, col: str) -> str:
    vc = members[col].value_counts()
    return str(vc.index[0]) if len(vc) else "?"


def _closest_ids(emb: np.ndarray, members: pd.DataFrame) -> np.ndarray:
    """Ids of the `_CLOSEST` members most similar to the cluster mean vector."""
    member_ids = members["id"].to_numpy()
    sims = analysis.similarity_to(emb, tuple(int(i) for i in member_ids))
    order = np.argsort(-sims[member_ids])[:_CLOSEST]
    return member_ids[order]


def render(df_all: pd.DataFrame, emb: np.ndarray) -> None:
    if len(df_all) == 0:
        st.info("No objects to summarise.")
        return

    present = df_all["cluster"].unique().tolist()
    clusters = sorted([c for c in present if c != -1])
    if -1 in present:
        clusters.append(-1)

    header = st.columns(_COLS)
    for col, lab in zip(header, _LABELS):
        col.markdown(f"**{lab}**")
    st.divider()

    by_id = df_all.set_index("id")
    for c in clusters:
        members = df_all[df_all["cluster"] == c]
        if len(members) == 0:
            continue
        nearest = _closest_ids(emb, members)
        row = st.columns(_COLS)
        row[0].markdown(f"**{c}**" if c != -1 else "**-1** _(outliers)_")
        row[1].write(len(members))
        row[2].write(_mode(members, "drone_type"))
        row[3].write(_mode(members, "color"))
        row[4].write(_mode(members, "size"))
        row[5].write(_mode(members, "position"))
        with row[6]:
            img_cols = st.columns(len(nearest))
            for ic, oid in zip(img_cols, nearest):
                rowdf = by_id.loc[int(oid)]
                ic.image(thumbs.get_thumb(rowdf, "context"),
                         use_container_width=True)
                ic.caption(f"id {int(oid)}")
