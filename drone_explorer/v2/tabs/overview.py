"""Overview tab: one row per cluster (-1 outliers last).

Each row shows the cluster's count, the most common values of the table's
label columns (schema-discovered, up to 4), and the 8 objects closest
(cosine similarity) to the cluster's embedding-space mean.

Depends on: analysis, schema, thumbs. (Dataset-level summary: uses ALL objects,
not the filtered view — cluster membership does not change with filters.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import analysis, schema, thumbs

_CLOSEST = 8
_MAX_MODE_COLS = 4


def _mode_cols(df_all: pd.DataFrame) -> list:
    """The label columns summarised with a mode (cluster excluded, capped)."""
    return [c for c in schema.categorical_columns(df_all) if c != "cluster"][
        :_MAX_MODE_COLS]


def _widths(n_mode: int) -> list:
    """Column widths: cluster, count, one per mode column, then thumbnails."""
    return [1.1, 0.7] + [0.9] * n_mode + [5.0]


def _labels(mcols: list) -> list:
    """Header labels matching _widths()."""
    return ["cluster", "count", *mcols, f"{_CLOSEST} closest to cluster mean"]


def _mode(members: pd.DataFrame, col: str) -> str:
    """Most common value of `col` among the cluster's members ("?" if none)."""
    vc = members[col].value_counts()
    return str(vc.index[0]) if len(vc) else "?"


def _closest_ids(emb: np.ndarray, members: pd.DataFrame) -> np.ndarray:
    """Ids of the `_CLOSEST` members most similar to the cluster mean vector."""
    member_ids = members["id"].to_numpy()
    sims = analysis.similarity_to(emb, tuple(int(i) for i in member_ids))
    order = np.argsort(-sims[member_ids])[:_CLOSEST]
    return member_ids[order]


def render(df_all: pd.DataFrame, emb: np.ndarray) -> None:
    """One row per cluster: count, mode of each label column, and the
    _CLOSEST objects to the cluster mean (outliers -1 last)."""
    if len(df_all) == 0:
        st.info("No objects to summarise.")
        return
    mcols = _mode_cols(df_all)

    present = df_all["cluster"].unique().tolist()
    clusters = sorted([c for c in present if c != -1])
    if -1 in present:
        clusters.append(-1)

    header = st.columns(_widths(len(mcols)))
    for col, lab in zip(header, _labels(mcols)):
        col.markdown(f"**{lab}**")
    st.divider()

    by_id = df_all.set_index("id")
    for c in clusters:
        members = df_all[df_all["cluster"] == c]
        if len(members) == 0:
            continue
        nearest = _closest_ids(emb, members)
        row = st.columns(_widths(len(mcols)))
        row[0].markdown(f"**{c}**" if c != -1 else "**-1** _(outliers)_")
        row[1].write(len(members))
        for i, mc in enumerate(mcols):
            row[2 + i].write(_mode(members, mc))
        with row[2 + len(mcols)]:
            img_cols = st.columns(len(nearest))
            for ic, oid in zip(img_cols, nearest):
                rowdf = by_id.loc[int(oid)]
                ic.image(thumbs.get_thumb(rowdf, "context"),
                         use_container_width=True)
                ic.caption(f"id {int(oid)}")
